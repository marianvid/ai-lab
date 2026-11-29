// The Access page: On/Off, the clients, the log, Security.

import assert from 'node:assert/strict';
import { afterEach, describe, it } from 'node:test';

import { button, installDom, settle } from './support/dom.js';

const CLIENTS = { clients: [
  { name: 'scheduler-linux', registered_at: 1, last_call_at: 1760700000,
    heartbeat_at: 1760700000 },
  { name: 'voice-studio', registered_at: 1, last_call_at: null, heartbeat_at: null },
] };
const BASE = {
  '/api/power': { on: true, since: null },
  '/api/clients': CLIENTS,
  '/api/journal': { lines: [{ id: 1, at: 1760700000, text: 'qwen36: starting' }],
                            last_id: 1 },
  '/api/security': { require_token: false, login_required: false, password_set: false },
};

let open = null;

afterEach(() => {
  if (!open) return;
  open.view.stopRefreshing();
  open.context.window.close();
  open = null;
});

async function renderPage(responses = BASE) {
  const context = installDom(responses);
  const view = await import(`../../ai_lab/web/js/views/access.js?${Math.random()}`);
  open = { view, context };
  await view.render(context.view);
  await settle();
  return context;
}

describe('the Access page', () => {
  it('shows the clients with their last call and heartbeat, and the log', async () => {
    const { view } = await renderPage();
    const text = view.textContent;
    assert.match(text, /scheduler-linux/);
    assert.match(text, /Last heartbeat/);
    assert.doesNotMatch(text, /Reservations announced/);
    assert.match(text, /qwen36: starting/);
    assert.match(text, /Set password/);
  });

  it('registers a lab client, and marks the lab clients in the list', async () => {
    const listed = { clients: [{ ...CLIENTS.clients[0] },
      { name: 'ai-lab-experiments', registered_at: 1, last_call_at: null, heartbeat_at: null,
        lab: true }] };
    const { view, calls, document } = await renderPage({ ...BASE, '/api/clients': listed,
      'POST /api/clients': { name: 'lab-two', token: 'shown-once', lab: true, note: 'Keep it.' } });
    const rows = [...view.querySelectorAll('tr')].map((row) => row.textContent);
    assert.match(rows.find((text) => text.includes('ai-lab-experiments')), /lab/);
    assert.doesNotMatch(rows.find((text) => text.includes('scheduler-linux')), /\blab\b/);
    view.querySelector('input[type="text"]').value = 'lab-two';
    view.querySelector('[data-lab]').checked = true;
    button(view, 'Register').click();
    await settle();
    const sent = calls.find((call) => call.method === 'POST' && call.path === '/api/clients');
    assert.deepEqual(JSON.parse(sent.body), { name: 'lab-two', lab: true });
    const notice = document.querySelector('dialog.notice');
    assert.match(notice.textContent, /shown-once/);
    notice.querySelector('button').click();
    await settle();
  });

  it('registers an ordinary client unless Lab is ticked', async () => {
    const { view, calls, document } = await renderPage({ ...BASE,
      'POST /api/clients': { name: 'plain', token: 't', lab: false, note: 'Keep it.' } });
    view.querySelector('input[type="text"]').value = 'plain';
    button(view, 'Register').click();
    await settle();
    const sent = calls.find((call) => call.method === 'POST' && call.path === '/api/clients');
    assert.deepEqual(JSON.parse(sent.body), { name: 'plain', lab: false });
    document.querySelector('dialog.notice button').click();
    await settle();
  });

  it('switches AI-Lab Off', async () => {
    const { view, calls } = await renderPage({ ...BASE, 'POST /api/power': { on: false } });
    button(view, 'Switch Off').click();
    await settle();
    const sent = calls.find((call) => call.method === 'POST' && call.path === '/api/power');
    assert.deepEqual(JSON.parse(sent.body), { on: false });
  });

  it('shows a capped client\'s caps and what it has in flight, and saves new caps', async () => {
    const capped = { clients: [{ name: 'vm-sqwad', registered_at: 1, last_call_at: null,
      heartbeat_at: null, caps: { max_tokens_in_flight: 77141, max_calls_at_once: 4 },
      in_flight: { tokens: 12000, calls: 1 } }] };
    const { view, calls } = await renderPage({ ...BASE, '/api/clients': capped,
      'PATCH /api/clients/vm-sqwad/caps': { name: 'vm-sqwad', caps: {} } });
    assert.match(view.textContent, /1 calls, 12,000 tokens/);
    const tokens = view.querySelector('[data-cap="max_tokens_in_flight"]');
    const callsBox = view.querySelector('[data-cap="max_calls_at_once"]');
    assert.equal(tokens.value, '77141');
    tokens.value = '90000';
    callsBox.value = '';
    button(view, 'Save caps').click();
    await settle();
    const sent = calls.find((call) => call.method === 'PATCH');
    assert.equal(sent.path, '/api/clients/vm-sqwad/caps');
    assert.deepEqual(JSON.parse(sent.body), { max_tokens_in_flight: 90000, max_calls_at_once: null });
  });

  it('warns while the token requirement does not hold, and not otherwise', async () => {
    const half = { require_token: true, login_required: false, password_set: false,
                   token_holds: false, session_days: 30 };
    const { view } = await renderPage({ ...BASE, '/api/security': half });
    assert.match(view.textContent, /does not hold on this machine until login is on/);
    open.view.stopRefreshing();
    const { view: fine } = await renderPage();
    assert.doesNotMatch(fine.textContent, /does not hold/);
  });

  it('saves how long a login holds, in days', async () => {
    const security = { ...BASE['/api/security'], token_holds: true, session_days: 30 };
    const { view, calls } = await renderPage({ ...BASE, '/api/security': security,
      'PATCH /api/security': { ...security, session_days: 90 } });
    const days = view.querySelector('input[data-security="session_days"]');
    assert.equal(days.value, '30');
    days.value = '90';
    const save = [...view.querySelectorAll('button')]
      .find((item) => item.textContent === 'Save' && item.parentElement.contains(days));
    save.click();
    await settle();
    const sent = calls.find((call) => call.method === 'PATCH' && call.path === '/api/security');
    assert.deepEqual(JSON.parse(sent.body), { session_days: 90 });
  });

  it('shows the mailbox\'s two numbers and the shortest password, and the hash only as text', async () => {
    // Audit m22: Security settings that were on no page.
    const security = { ...BASE['/api/security'], token_holds: true, session_days: 30,
                       password_min: 8, mailbox_keep: 2000, mailbox_max_chars: 20000,
                       password_hash: { kind: 'scrypt', n: 16384, r: 8, p: 1 } };
    const { view, calls } = await renderPage({ ...BASE, '/api/security': security,
      'PATCH /api/security': security });
    for (const key of ['password_min', 'mailbox_keep', 'mailbox_max_chars']) {
      assert.ok(view.querySelector(`input[data-security="${key}"]`), key);
    }
    assert.match(view.textContent, /scrypt, cost 16384/);
    const keep = view.querySelector('input[data-security="mailbox_keep"]');
    keep.value = '500';
    [...keep.parentElement.querySelectorAll('button')][0].click();
    await settle();
    const sent = calls.find((call) => call.method === 'PATCH' && call.path === '/api/security');
    assert.deepEqual(JSON.parse(sent.body), { mailbox_keep: 500 });
  });

  it('keeps what is typed when a save is refused', async () => {
    // Audit L62: a refused save redrew the page and erased the field.
    const security = { ...BASE['/api/security'], token_holds: true, mailbox_keep: 2000 };
    const { view, calls } = await renderPage({ ...BASE, '/api/security': security,
      'PATCH /api/security': { __status: 400, error: 'mailbox_keep must be between 10 and 100000' } });
    const keep = view.querySelector('input[data-security="mailbox_keep"]');
    keep.value = '5';
    [...keep.parentElement.querySelectorAll('button')][0].click();
    await settle();
    document.querySelectorAll('dialog').forEach((dialog) => dialog.close());
    await settle();
    assert.ok(calls.some((call) => call.method === 'PATCH'));
    assert.equal(view.querySelector('input[data-security="mailbox_keep"]').value, '5');
  });

  it('says when AI-Lab is Off', async () => {
    const { view } = await renderPage({ ...BASE, '/api/power': { on: false, since: 1760700000 },
                                        '/api/clients': { clients: [] } });
    assert.doesNotMatch(view.textContent, /reservation/i);
    assert.match(view.textContent, /Off since/);
    assert.ok(button(view, 'Switch On'));
  });
});
