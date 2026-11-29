// The owner's TODO list for AI-Lab (ai_lab/config/todo.py): read-only, kept up to
// date by the ai-lab discussion in the private opts repository. This machine's
// items (common to both, then its own) come first, grouped by state; the
// other machine's are below, folded.

import { api } from '../api.js';
import { element } from '../format.js';

const MACHINE = { mac: 'Mac', linux: 'Linux (CT 102)', both: 'both machines' };
const STATES = [
  ['todo', 'To do'],
  ['waiting', 'Waiting'],
  ['kept', 'Kept as it is'],
];
const WHO = { owner: 'yours', 'ai-lab': 'ai-lab' };

function section(title, children) {
  return element('div', { class: 'section' }, [
    element('h3', { text: title }),
    element('div', { class: 'card' }, children),
  ]);
}

function itemRow(item) {
  const facts = [
    `on ${MACHINE[item.where] || item.where}`,
    item.who ? `whose move: ${WHO[item.who] || item.who}` : '',
    item.since ? `since ${item.since}` : '',
  ].filter(Boolean).join(' · ');
  return element('div', { class: 'todo-item', 'data-todo': item.id || item.title }, [
    element('strong', { text: item.title }),
    item.detail ? element('div', { text: item.detail }) : null,
    element('div', { class: 'muted', text: facts }),
  ]);
}

function byState(items) {
  return STATES.map(([state, title]) => {
    const rows = items.filter((item) => item.state === state);
    return rows.length ? section(`${title} (${rows.length})`, rows.map(itemRow)) : null;
  }).filter(Boolean);
}

export async function render(container) {
  const list = await api.todo();
  const here = list.items.filter((item) => item.here);
  const there = list.items.filter((item) => !item.here);
  const other = list.machine === 'mac' ? 'linux' : 'mac';
  const parts = [
    element('p', { class: 'muted',
      text: `This machine: ${MACHINE[list.machine] || list.machine}. Read-only: ask in the `
        + 'ai-lab discussion to change it.' }),
  ];
  if (list.problem) parts.push(element('p', { class: 'error', text: list.problem }));
  parts.push(...byState(here));
  if (!list.problem && !here.length) parts.push(element('p', { text: 'Nothing to do here.' }));
  if (there.length) {
    parts.push(element('details', { class: 'other-machine' }, [
      element('summary', { text: `Only on ${MACHINE[other]} (${there.length})` }),
      ...byState(there),
    ]));
  }
  container.replaceChildren(element('div', { class: 'columns' }, parts));
}
