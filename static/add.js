// --- helpers -------------------------------------------------
const chat = document.getElementById('chat');
const box  = document.getElementById('box');
const send = document.getElementById('send');

function addText(role, text) {
  const row = document.createElement('div');
  row.className = 'row ' + (role === 'me' ? 'me' : '');
  const b = document.createElement('div');
  b.className = 'bubble';
  b.innerText = text;
  row.appendChild(b);
  chat.appendChild(row);
  chat.scrollTop = chat.scrollHeight;
}

function addHTML(role, html) {
  const row = document.createElement('div');
  row.className = 'row ' + (role === 'me' ? 'me' : '');
  const b = document.createElement('div');
  b.className = 'bubble';
  b.innerHTML = html;              // used only for our trusted button HTML
  row.appendChild(b);
  chat.appendChild(row);
  chat.scrollTop = chat.scrollHeight;
}

let thinkingRow = null;
function showThinking() {
  hideThinking();
  const row = document.createElement('div');
  row.className = 'row';
  const b = document.createElement('div');
  b.className = 'bubble';
  b.innerText = '…';
  row.appendChild(b);
  chat.appendChild(row);
  chat.scrollTop = chat.scrollHeight;
  thinkingRow = row;
}
function hideThinking() {
  if (thinkingRow && thinkingRow.parentNode) {
    thinkingRow.parentNode.removeChild(thinkingRow);
  }
  thinkingRow = null;
}

// --- main ask() ----------------------------------------------
async function ask(q) {
  const text = q ?? box.value.trim();
  if (!text) return;
  addText('me', text);
  box.value = '';
  showThinking();

  try {
    const r = await fetch('/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: text })
    });
    let data;
    try { data = await r.json(); } catch { data = { error: 'Non-JSON response' }; }

    hideThinking();

    // always print the answer text
    addText('bot', data.answer || data.error || 'Error');

    // if backend gave an escalation URL, render a button right under the answer
    if (data.contact_url) {
      const safeUrl = String(data.contact_url);
      addHTML('bot',
        `<a class="btn" href="${safeUrl}" target="_blank" rel="noopener noreferrer">
           Contact Department
         </a>`);
    }
  } catch (e) {
    hideThinking();
    addText('bot', 'Network error');
  }
}

// --- events ---------------------------------------------------
send.addEventListener('click', () => ask());
box.addEventListener('keydown', e => { if (e.key === 'Enter') ask(); });

// quick chips
document.querySelectorAll('.chip').forEach(ch => {
  ch.addEventListener('click', () => ask(ch.dataset.q));
});
