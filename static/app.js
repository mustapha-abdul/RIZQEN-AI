const $ = selector => document.querySelector(selector);
const state = { messages: [], history: [], reasoning: false, busy: false };
const input = $("#messageInput");
const messages = $("#messages");
const welcome = $("#welcome");
const form = $("#chatForm");
const send = $("#sendButton");

function setConnection(value) {
  $("#connectionStatus").textContent = value;
}

async function checkHealth() {
  try {
    const response = await fetch("/health");
    const health = await response.json();
    if (health.model_provider_configured) {
      setConnection("Connected model");
      $("#modelLabel").textContent = "Connected model";
    } else if (health.local_model_available) {
      setConnection("Foundation model loaded · experimental");
      $("#modelLabel").textContent = "RIZQEN Foundation 0.1";
    } else {
      setConnection("API online · model not loaded");
      $("#modelLabel").textContent = "RIZQEN Foundation 0.1";
    }
  } catch {
    setConnection("Connection unavailable");
  }
}

function escapeHTML(value) {
  return value.replace(/[&<>"']/g, character => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  })[character]);
}

function showMessage(role, content, error = false) {
  const element = document.createElement("article");
  element.className = "message " + role + (error ? " error" : "");
  const label = role === "user" ? "YOU" :
    role === "model_sample" ? "RIZQEN FOUNDATION · RAW SAMPLE" : "RIZQEN AI";
  element.innerHTML = '<div class="message-label">' + label + '</div><div>' +
    escapeHTML(content) + '</div>';
  messages.appendChild(element);
  messages.classList.add("visible");
  welcome.style.display = "none";
  element.scrollIntoView({ behavior: "smooth", block: "nearest" });
  return element;
}

function addHistory(title) {
  state.history.unshift({ title: title.slice(0, 42) + (title.length > 42 ? "…" : ""), messages: [...state.messages] });
  renderHistory();
}

function renderHistory() {
  const list = $("#historyList");
  list.innerHTML = "";
  if (!state.history.length) {
    list.innerHTML = '<div class="empty-history">Your conversations will appear here.</div>';
    return;
  }
  state.history.slice(0, 12).forEach(item => {
    const button = document.createElement("button");
    button.className = "history-item";
    button.textContent = item.title;
    button.onclick = () => {
      state.messages = [...item.messages];
      messages.innerHTML = "";
      messages.classList.remove("visible");
      welcome.style.display = "none";
      state.messages.forEach(message => showMessage(message.role, message.content, message.error));
    };
    list.appendChild(button);
  });
}

function resetChat() {
  if (state.messages.length) {
    addHistory(state.messages.find(message => message.role === "user")?.content || "New conversation");
  }
  state.messages = [];
  messages.innerHTML = "";
  messages.classList.remove("visible");
  welcome.style.display = "";
  input.value = "";
  input.focus();
}

function resizeInput() {
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight, 160) + "px";
}

async function sendMessage(text) {
  if (!text.trim() || state.busy) return;
  state.busy = true;
  send.disabled = true;
  const prompt = text.trim();
  state.messages.push({ role: "user", content: prompt });
  showMessage("user", prompt);
  input.value = "";
  resizeInput();
  const waiting = showMessage("assistant", "Preparing a model response…");

  try {
    const healthResponse = await fetch("/health");
    const health = await healthResponse.json();
    let answer;
    let displayRole = "assistant";

    if (health.model_provider_configured) {
      const response = await fetch("/v1/chat/completions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          messages: state.messages.map(message => ({
            role: message.role === "model_sample" ? "assistant" : message.role,
            content: message.content
          })),
          temperature: 0.7
        })
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "The request could not be completed.");
      answer = data.choices?.[0]?.message?.content;
      if (!answer) throw new Error("The model returned an empty response.");
    } else if (health.local_model_available) {
      let response;
      for (let attempt = 0; attempt < 3; attempt++) {
        response = await fetch("/experimental/generate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt, max_new_tokens: 24, temperature: 0.8 })
        });
        if (response.status < 500 || attempt === 2) break;
        await new Promise(resolve => setTimeout(resolve, 2500));
      }
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "The RIZQEN model could not generate text.");
      answer = (data.text || "(The model produced no visible text.)") +
        "\n\n" + data.warning;
      displayRole = "model_sample";
    } else {
      throw new Error("The RIZQEN foundation checkpoint is not loaded on this server yet.");
    }

    waiting.remove();
    state.messages.push({ role: displayRole, content: answer });
    showMessage(displayRole, answer);
  } catch (error) {
    waiting.remove();
    const message = error.message || "Something went wrong.";
    showMessage("assistant", message, true);
    state.messages.push({ role: "assistant", content: message, error: true });
  } finally {
    state.busy = false;
    send.disabled = false;
    input.focus();
  }
}

form.addEventListener("submit", event => {
  event.preventDefault();
  sendMessage(input.value);
});
input.addEventListener("input", resizeInput);
input.addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});
document.querySelectorAll("[data-prompt]").forEach(button => {
  button.addEventListener("click", () => {
    input.value = button.dataset.prompt;
    form.requestSubmit();
  });
});

$("#newChat").onclick = resetChat;
$("#clearHistory").onclick = () => {
  state.history = [];
  renderHistory();
};
$("#menuButton").onclick = () => {
  $("#sidebar").classList.add("open");
  $("#scrim").classList.add("show");
};
$("#closeSidebar").onclick = $("#scrim").onclick = () => {
  $("#sidebar").classList.remove("open");
  $("#scrim").classList.remove("show");
};
$("#themeButton").onclick = () => {
  document.body.classList.toggle("light");
  $("#themeButton").textContent = document.body.classList.contains("light") ? "☾" : "☼";
};
$("#reasonButton").onclick = () => {
  state.reasoning = !state.reasoning;
  $("#reasonButton").classList.toggle("selected", state.reasoning);
  $("#reasonButton").innerHTML = '✧ <span>Reasoning ' + (state.reasoning ? "on" : "") + '</span><i class="toggle-dot"></i>';
};
$("#attachButton").onclick = () => $("#fileInput").click();
$("#fileInput").onchange = event => {
  const file = event.target.files[0];
  if (file) {
    input.value += (input.value ? "\n" : "") + "[Attached file: " + file.name + "]";
    resizeInput();
  }
};
$("#settingsButton").onclick = () => alert("RIZQEN is in its first foundation-model preview. More settings will be added as capabilities grow.");
$("#helpButton").onclick = () => alert("RIZQEN currently generates raw text from its first small foundation model. It is not yet instruction-tuned and may produce incoherent or incorrect output.");
document.querySelectorAll("[data-view]").forEach(button => {
  button.onclick = () => {
    document.querySelectorAll("[data-view]").forEach(item => item.classList.remove("active"));
    button.classList.add("active");
    if (button.dataset.view === "explore") {
      alert("Explore tools are being built. The current model preview is available in Chat.");
    }
  };
});

checkHealth();
setInterval(checkHealth, 30000);
