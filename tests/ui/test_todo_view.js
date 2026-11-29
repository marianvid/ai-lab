// The TODO page: this machine's items by state, the other machine's folded.

import assert from 'node:assert/strict';
import { afterEach, describe, it } from 'node:test';

import { installDom, settle } from './support/dom.js';

const ITEMS = [
  { id: 'common', title: 'One writer at a time', detail: 'A lock file.', where: 'both',
    state: 'todo', who: 'ai-lab', since: '2026-11-29', here: true },
  { id: 'mac-todo', title: 'oMLX as a new Mac engine', detail: '', where: 'mac', state: 'todo',
    who: 'owner', since: '', here: true },
  { id: 'songs', title: 'Songs between the machines', detail: '', where: 'both', state: 'waiting',
    who: 'music', since: '', here: true },
  { id: 'kept', title: 'No scope per client', detail: '', where: 'both', state: 'kept',
    who: 'owner', since: '', here: true },
  { id: 'linux', title: 'Speculative decoding', detail: '', where: 'linux', state: 'todo',
    who: 'owner', since: '', here: false },
];

let open = null;

afterEach(() => {
  if (!open) return;
  open.window.close();
  open = null;
});

async function renderPage(list) {
  const context = installDom({ '/api/todo': list });
  open = context;
  const view = await import(`../../ai_lab/web/js/views/todo.js?${Math.random()}`);
  await view.render(context.view);
  await settle();
  return context.view;
}

describe('the TODO page', () => {
  it('shows this machine\'s items by state, and the other machine\'s folded below', async () => {
    const page = await renderPage({ machine: 'mac', items: ITEMS, problem: '' });
    const headings = [...page.querySelectorAll('h3')].map((h) => h.textContent);
    assert.deepEqual(headings.slice(0, 3), ['To do (2)', 'Waiting (1)', 'Kept as it is (1)']);
    assert.match(page.textContent, /This machine: Mac\. Read-only/);
    const common = page.querySelector('[data-todo="common"]').textContent;
    assert.match(common, /A lock file\./);
    assert.match(common, /on both machines · whose move: ai-lab · since 2026-11-29/);
    assert.match(page.querySelector('[data-todo="mac-todo"]').textContent, /whose move: yours/);
    const other = page.querySelector('details.other-machine');
    assert.match(other.querySelector('summary').textContent, /Only on Linux \(CT 102\) \(1\)/);
    assert.ok(other.querySelector('[data-todo="linux"]'), 'the Linux item is not under the fold');
    assert.equal(page.querySelector('details [data-todo="common"]'), null);
  });

  it('says why when the list cannot be read', async () => {
    const page = await renderPage({ machine: 'linux', items: [],
      problem: 'No TODO list on this machine: todo.json is not beside the configuration.' });
    assert.match(page.querySelector('.error').textContent, /todo\.json is not beside/);
    assert.equal(page.querySelector('details'), null);
    assert.doesNotMatch(page.textContent, /Nothing to do here/);
  });

  it('says when nothing is left here', async () => {
    const page = await renderPage({ machine: 'linux', items: [{ ...ITEMS[1], here: false }],
      problem: '' });
    assert.match(page.textContent, /Nothing to do here\./);
    assert.match(page.querySelector('details summary').textContent, /Only on Mac \(1\)/);
  });
});
