const $=s=>document.querySelector(s);
const state={messages:[],history:[],reasoning:false,busy:false};
const input=$("#messageInput"),messages=$("#messages"),welcome=$("#welcome"),form=$("#chatForm"),send=$("#sendButton");
function setConnection(text){$("#connectionStatus").textContent=text}
async function checkHealth(){try{const r=await fetch("/health");const d=await r.json();setConnection(d.model_provider_configured?"Model connected":"API online · model not configured")}catch{setConnection("Connection unavailable")}}
function escapeHTML(s){return s.replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]))}
function showMessage(role,content,error=false){const el=document.createElement("article");el.className="message "+role+(error?" error":"");el.innerHTML='<div class="message-label">'+(role==="user"?"YOU":"RIZQEN AI")+'</div><div>'+escapeHTML(content)+'</div>';messages.appendChild(el);messages.classList.add("visible");welcome.style.display="none";el.scrollIntoView({behavior:"smooth",block:"nearest"});return el}
function addHistory(text){const title=text.slice(0,42)+(text.length>42?"…":"");state.history.unshift({title,messages:[...state.messages]});renderHistory()}
function renderHistory(){const list=$("#historyList");list.innerHTML="";if(!state.history.length){list.innerHTML='<div class="empty-history">Your conversations will appear here.</div>';return}state.history.slice(0,12).forEach((item,i)=>{const b=document.createElement("button");b.className="history-item";b.textContent=item.title;b.onclick=()=>{state.messages=item.messages;messages.innerHTML="";messages.classList.remove("visible");welcome.style.display="none";state.messages.forEach(m=>showMessage(m.role,m.content,m.error));};list.appendChild(b)})}
function resetChat(){if(state.messages.length)addHistory(state.messages.find(m=>m.role==="user")?.content||"New conversation");state.messages=[];messages.innerHTML="";messages.classList.remove("visible");welcome.style.display="";input.value="";input.focus()}
async function sendMessage(text){if(!text.trim()||state.busy)return;state.busy=true;send.disabled=true;const userText=text.trim();state.messages.push({role:"user",content:userText});showMessage("user",userText);input.value="";resizeInput();const waiting=showMessage("assistant","Thinking…");try{const response=await fetch("/v1/chat/completions",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({messages:state.messages.map(m=>({role:m.role,content:m.content})),temperature:0.7})});const data=await response.json();if(!response.ok)throw new Error(data.detail||"The request could not be completed.");const answer=data.choices?.[0]?.message?.content;if(!answer)throw new Error("The model returned an empty response.");waiting.remove();state.messages.push({role:"assistant",content:answer});showMessage("assistant",answer)}catch(err){waiting.remove();const msg=err.message||"Something went wrong.";showMessage("assistant",msg,true);state.messages.push({role:"assistant",content:msg,error:true})}finally{state.busy=false;send.disabled=false;input.focus()}}
function resizeInput(){input.style.height="auto";input.style.height=Math.min(input.scrollHeight,160)+"px"}
form.addEventListener("submit",e=>{e.preventDefault();sendMessage(input.value)});
input.addEventListener("input",resizeInput);
input.addEventListener("keydown",e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();form.requestSubmit()}});
document.querySelectorAll("[data-prompt]").forEach(b=>b.addEventListener("click",()=>{input.value=b.dataset.prompt;form.requestSubmit()}));
$("#newChat").onclick=resetChat;$("#clearHistory").onclick=()=>{state.history=[];renderHistory()};
$("#menuButton").onclick=()=>{$("#sidebar").classList.add("open");$("#scrim").classList.add("show")};
$("#closeSidebar").onclick=$("#scrim").onclick=()=>{$("#sidebar").classList.remove("open");$("#scrim").classList.remove("show")};
$("#themeButton").onclick=()=>{document.body.classList.toggle("light");$("#themeButton").textContent=document.body.classList.contains("light")?"☾":"☼"};
$("#reasonButton").onclick=()=>{state.reasoning=!state.reasoning;$("#reasonButton").classList.toggle("selected",state.reasoning);$("#reasonButton").innerHTML=(state.reasoning?"✧":"✧")+' <span>Reasoning '+(state.reasoning?"on":"")+'</span><i class="toggle-dot"></i>'};
$("#attachButton").onclick=()=>$("#fileInput").click();
$("#fileInput").onchange=e=>{const f=e.target.files[0];if(f){input.value+=(input.value?"\n":"")+"[Attached file: "+f.name+"]";resizeInput()}};
$("#settingsButton").onclick=()=>alert("Settings will be available in a future RIZQEN AI update.");
$("#helpButton").onclick=()=>alert("RIZQEN AI is in early development. More help and updates are coming.");
document.querySelectorAll("[data-view]").forEach(b=>b.onclick=()=>{document.querySelectorAll("[data-view]").forEach(x=>x.classList.remove("active"));b.classList.add("active");if(b.dataset.view==="explore")alert("Explore is coming in a future update.")});
checkHealth();setInterval(checkHealth,30000);
