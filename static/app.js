const $ = selector => document.querySelector(selector);
const STORAGE_KEY = "rizqen-history";
const state = { messages: [], history: loadHistory(), currentId: Date.now(), busy: false, connected: false };
const input = $("#messageInput");
const messages = $("#messages");
const welcome = $("#welcome");
const form = $("#chatForm");
const send = $("#sendButton");

function setConnection(value) {
  $("#connectionStatus").textContent = value;
}

function loadHistory() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY));
    return Array.isArray(saved) ? saved : [];
  } catch {
    return [];
  }
}

function saveHistory() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state.history.slice(0, 12)));
  } catch {}
}

function applyMode(connected) {
  state.connected = connected;
  input.placeholder = connected ? "Ask RIZQEN anything..." : "Enter a short prompt to test RIZQEN’s foundation model...";
  $("#welcomeCopy").textContent = connected
    ? "Ask a question, plan something or explore an idea."
    : "Chat is not switched on yet. Messages show raw samples from RIZQEN’s experimental foundation model.";
  $("#disclaimer").textContent = connected
    ? "Answers come from a third-party model and can be wrong. Check important facts. Don’t share private information."
    : "Early research preview: generated text is incoherent. Do not rely on it for decisions.";
}

async function checkHealth() {
  try {
    const response = await fetch("/health");
    const health = await response.json();
    applyMode(Boolean(health.model_provider_configured));
    if (health.model_provider_configured) {
      setConnection("Online");
      $("#modelLabel").textContent = "RIZQEN AI";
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

function rememberChat() {
  const first = state.messages.find(message => message.role === "user");
  if (!first) return;
  const title = first.content.slice(0, 42) + (first.content.length > 42 ? "…" : "");
  state.history = state.history.filter(item => item.id !== state.currentId);
  state.history.unshift({ id: state.currentId, title, messages: [...state.messages] });
  saveHistory();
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
      if (state.busy) return;
      state.currentId = item.id;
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
  if (state.busy) return;
  state.currentId = Date.now();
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
  if (text.length > 8000) {
    alert("That message is too long. Please keep it under 8,000 characters.");
    return;
  }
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
          messages: state.messages
            .filter(message => !message.error && message.role !== "model_sample")
            .slice(-20)
            .map(message => ({ role: message.role, content: message.content.slice(0, 8000) })),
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
    rememberChat();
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
  saveHistory();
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
$("#attachButton").onclick = () => $("#fileInput").click();
$("#fileInput").onchange = async event => {
  const file = event.target.files[0];
  event.target.value = "";
  if (!file) return;
  const text = file.size <= 24000 ? await file.text() : "";
  const combined = input.value + (input.value ? "\n\n" : "") + "File " + file.name + ":\n" + text;
  if (!text || combined.length > 8000) {
    alert("Please attach a text file that keeps your message under 8,000 characters.");
    return;
  }
  input.value = combined;
  resizeInput();
};
$("#settingsButton").onclick = () => alert("RIZQEN is in its first foundation-model preview. More settings will be added as capabilities grow.");
$("#helpButton").onclick = () => alert(state.connected
  ? "RIZQEN AI answers using a third-party model. It can make mistakes."
  : "Chat is not switched on yet. The small foundation model only produces raw, incoherent text.");
renderHistory();
checkHealth();
setInterval(checkHealth, 30000);
