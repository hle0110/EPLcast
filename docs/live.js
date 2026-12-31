(function () {
  'use strict';

  const FEED = 'https://site.api.espn.com/apis/site/v2/sports/soccer/';
  const MINUTE = 60 * 1000;
  const HOUR = 60 * MINUTE;
  const LIVE_WAIT = 30 * 1000;
  const QUIET_WAIT = 5 * MINUTE;
  const SOON = 15 * MINUTE;
  const LONGEST_MATCH = 3.5 * HOUR;
  const KEEP_FINISHED = 24 * HOUR;
  const LOOK_AHEAD = 24 * HOUR;
  const NAME_WINDOW = 36 * HOUR;
  const MOVED_WINDOW = 21 * 24 * HOUR;
  const TIMEOUT = 12 * 1000;
  const SPAN = 10;
  const ADDED_STEPS = 8;
  const FIRST_ADDED = 45;
  const SECOND_ADDED = 91;
  const HALF_TIME = 46;
  const GENERIC = new Set(['ac', 'afc', 'aj', 'as', 'bc', 'ca', 'calcio', 'cd', 'cf', 'club', 'de', 'fc', 'fk', 'if', 'ogc', 'olympique',
    'racing', 'rc', 'rcd', 'real', 'sc', 'sco', 'sd', 'sk', 'sl', 'ss', 'ssc', 'stade', 'sv', 'the', 'tsg', 'ud', 'us', 'vfb', 'vfl', 'fsv', 'and', 'bk', 'nk']);

  const SHORT = { utd: 'united', man: 'manchester', inter: 'internazionale', st: 'saint', atl: 'atletico', rennais: 'rennes' };

  function words(name) {
    const plain = String(name).replace(/ø/gi, 'o').replace(/ß/g, 'ss').replace(/đ/gi, 'd').replace(/æ/gi, 'ae').replace(/ı/g, 'i')
      .normalize('NFKD').replace(/[\u0300-\u036f]/g, '').toLowerCase().replace(/['.\u2019]/g, '').replace(/[^a-z0-9 ]/g, ' ');
    return plain.split(/\s+/).filter(function (w) { return w && !/^\d+$/.test(w); })
      .map(function (w) { return SHORT[w] || w; });
  }

  function pairsOf(text) {
    const out = [];
    for (let i = 0; i < text.length - 1; i += 1) out.push(text.slice(i, i + 2));
    return out;
  }

  function similarity(first, second) {
    const a = words(first);
    const b = words(second);
    if (a.join(' ') === b.join(' ')) return 1;
    const coreA = a.filter(function (w) { return !GENERIC.has(w); });
    const coreB = b.filter(function (w) { return !GENERIC.has(w); });
    const x = coreA.length ? coreA : a;
    const y = coreB.length ? coreB : b;
    if (x.slice().sort().join(' ') === y.slice().sort().join(' ')) return 0.95;
    const shared = x.filter(function (w) { return y.includes(w); }).length;
    if (shared && shared === Math.min(x.length, y.length)) return 0.85;
    const left = pairsOf(x.join(''));
    const right = pairsOf(y.join(''));
    const rest = right.slice();
    let same = 0;
    left.forEach(function (p) {
      const at = rest.indexOf(p);
      if (at >= 0) { rest.splice(at, 1); same += 1; }
    });
    return left.length + right.length ? 0.8 * 2 * same / (left.length + right.length) : 0;
  }

  function sameClub(feedName, ourName, aliases) {
    if (aliases && aliases[feedName]) return aliases[feedName] === ourName ? 1 : 0;
    return similarity(feedName, ourName);
  }

  function closest(home, away, matches, aliases, lowest) {
    let best = null;
    let bestScore = 0;
    let second = 0;
    matches.forEach(function (m) {
      const h = sameClub(home, m.home, aliases);
      const a = sameClub(away, m.away, aliases);
      const score = Math.min(h, a) < lowest && Math.max(h, a) < 0.95 ? 0 : (h + a) / 2;
      if (score > bestScore) { second = bestScore; bestScore = score; best = m; } else if (score > second) { second = score; }
    });
    return bestScore >= 0.47 && bestScore - second >= 0.08 ? best : null;
  }

  function findMatch(home, away, kickoff, matches, aliases) {
    const gap = function (m) { return Math.abs(Date.parse(m.kickoff_utc) - kickoff); };
    const near = matches.filter(function (m) { return gap(m) <= NAME_WINDOW; });
    const moved = matches.filter(function (m) {
      return gap(m) > NAME_WINDOW && gap(m) <= MOVED_WINDOW && Math.min(sameClub(home, m.home, aliases), sameClub(away, m.away, aliases)) >= 0.8;
    });
    return closest(home, away, near, aliases, 0.2) || closest(home, away, moved, aliases, 0.8);
  }

  function outlook(model, rates, lead, redHome, redAway, slot, share) {
    let state = new Array(2 * SPAN + 1).fill(0);
    state[Math.max(-SPAN, Math.min(SPAN, lead)) + SPAN] = 1;
    const rh = Math.min(redHome, 2);
    const ra = Math.min(redAway, 2);
    const home = rates[0] * Math.pow(model.own_red, rh) * Math.pow(model.other_red, ra);
    const away = rates[1] * Math.pow(model.own_red, ra) * Math.pow(model.other_red, rh);
    for (let s = slot; s < model.pace.length; s += 1) {
      const steps = s === FIRST_ADDED || s === SECOND_ADDED ? ADDED_STEPS : 1;
      const pace = model.pace[s] * (s === slot ? share : 1) / steps;
      for (let k = 0; k < steps; k += 1) {
        const next = state.slice();
        for (let i = 0; i < state.length; i += 1) {
          const gap = Math.max(-2, Math.min(2, i - SPAN));
          const up = i < state.length - 1 ? state[i] * home * pace * model.lead[gap + 2] : 0;
          const down = i > 0 ? state[i] * away * pace * model.lead[2 - gap] : 0;
          next[i] -= up + down;
          if (up) next[i + 1] += up;
          if (down) next[i - 1] += down;
        }
        state = next;
      }
    }
    const sum = function (from, to) { return state.slice(from, to).reduce(function (t, v) { return t + v; }, 0); };
    return [sum(0, SPAN), state[SPAN], sum(SPAN + 1, state.length)];
  }

  function livePrediction(model, rates, prior, lead, redHome, redAway, position) {
    const now = outlook(model, rates, lead, redHome, redAway, position.slot, position.share);
    const start = outlook(model, rates, 0, 0, 0, 0, 1);
    const total = model.pace.reduce(function (t, v) { return t + v; }, 0);
    let left = model.pace[position.slot] * position.share;
    for (let s = position.slot + 1; s < model.pace.length; s += 1) left += model.pace[s];
    const raw = now.map(function (v, i) { return v * Math.pow(prior[i] / start[i], Math.min(1, left / total)); });
    const sum = raw[0] + raw[1] + raw[2];
    return raw.map(function (v) { return v / sum; });
  }

  function clockPosition(model, period, clock, halfTime) {
    if (halfTime) return { slot: HALF_TIME, share: 1 };
    const found = /^(\d+)'?(?:\+(\d+))?/.exec(String(clock || '').replace(/\s/g, ''));
    if (!found || (period !== 1 && period !== 2)) return null;
    const minute = Number(found[1]);
    const added = Number(found[2] || 0);
    const limit = period === 1 ? 45 : 90;
    if (added || minute > limit) {
      const k = added || minute - limit;
      const slot = period === 1 ? FIRST_ADDED : SECOND_ADDED;
      const table = model.added_left[period - 1];
      const at = function (i) { return table[Math.min(i, table.length - 1)]; };
      const oneMinute = Math.min(1, model.pace[slot - 1] / model.pace[slot]);
      return { slot: slot, share: Math.max((at(k - 1) + at(k)) / 2, oneMinute) };
    }
    if (period === 1) return { slot: Math.max(minute, 1) - 1, share: 0.5 };
    return { slot: Math.max(minute, 46), share: 0.5 };
  }

  function decimalOdds(text) {
    const value = String(text === undefined || text === null ? '' : text).trim().toUpperCase();
    if (value === 'EVEN') return 2;
    if (!/^[+-]?\d+(\.\d+)?$/.test(value)) return null;
    const number = Number(value);
    if (Math.abs(number) < 100) return null;
    return number > 0 ? 1 + number / 100 : 1 + 100 / -number;
  }

  function readOdds(list, inPlay) {
    const entry = (list || []).filter(function (o) { return o && o.moneyline; })[0];
    if (!entry) return null;
    const stages = inPlay ? ['current'] : ['close', 'open'];
    for (let i = 0; i < stages.length; i += 1) {
      const prices = ['away', 'draw', 'home'].map(function (side) {
        const part = entry.moneyline[side];
        return part && part[stages[i]] ? decimalOdds(part[stages[i]].odds) : null;
      });
      if (prices.every(function (p) { return p; })) {
        const implied = prices.map(function (p) { return 1 / p; });
        const sum = implied[0] + implied[1] + implied[2];
        return { prices: prices, chances: implied.map(function (v) { return v / sum; }), name: (entry.provider && entry.provider.name) || 'Bookmaker' };
      }
    }
    return null;
  }

  function readEvent(event) {
    const contest = event && event.competitions && event.competitions[0];
    const status = event && (event.status || (contest && contest.status));
    if (!contest || !status || !status.type || !Array.isArray(contest.competitors)) return null;
    const side = function (where) { return contest.competitors.filter(function (t) { return t.homeAway === where; })[0]; };
    const home = side('home');
    const away = side('away');
    if (!home || !away || !home.team || !away.team) return null;
    const reds = [0, 0];
    (contest.details || []).forEach(function (d) {
      if (d && d.redCard && d.team) reds[String(d.team.id) === String(home.team.id) ? 0 : 1] += 1;
    });
    const kind = String(status.type.name || '');
    const stage = status.type.state;
    const broken = /POSTPONED|CANCELED|CANCELLED|ABANDONED|SUSPENDED|DELAYED|FORFEIT/.test(kind);
    return {
      home: home.team.displayName, away: away.team.displayName, kickoff: Date.parse(event.date),
      score: [Number(home.score), Number(away.score)], reds: reds, period: status.period, clock: status.displayClock,
      halfTime: /HALFTIME/.test(kind), stage: stage, broken: broken, note: status.type.description || '',
      detail: status.type.shortDetail || '', odds: readOdds(contest.odds, stage === 'in')
    };
  }

  function predict(model, match, state) {
    const prior = [match.away_win, match.draw, match.home_win];
    if (!state || state.stage !== 'in' || state.broken || !state.score.every(Number.isFinite)) return null;
    const position = clockPosition(model, state.period, state.clock, state.halfTime);
    if (!position) return null;
    return livePrediction(model, [match.expected_goals.home, match.expected_goals.away], prior,
      state.score[0] - state.score[1], state.reds[0], state.reds[1], position);
  }

  function percent(value) {
    if (value < 0.005) return '<1%';
    if (value > 0.995) return '>99%';
    return Math.round(value * 100) + '%';
  }

  function feedDay(time) {
    const parts = new Intl.DateTimeFormat('en-US', { timeZone: 'America/New_York', year: 'numeric', month: '2-digit', day: '2-digit' })
      .formatToParts(new Date(time)).reduce(function (all, p) { all[p.type] = p.value; return all; }, {});
    return parts.year + parts.month + parts.day;
  }

  function shownMatches(matches, now) {
    const times = matches.map(function (m) { return Date.parse(m.kickoff_utc); });
    const recent = matches.filter(function (m, i) { return times[i] <= now + LOOK_AHEAD && times[i] >= now - KEEP_FINISHED; });
    if (recent.some(function (m) { return Date.parse(m.kickoff_utc) > now - LONGEST_MATCH; })) return recent;
    const later = times.filter(function (t) { return t > now; });
    if (!later.length) return recent;
    const next = Math.min.apply(null, later);
    return recent.concat(matches.filter(function (m, i) { return times[i] >= next && times[i] < next + 14 * HOUR; }));
  }

  const tools = { words: words, similarity: similarity, findMatch: findMatch, outlook: outlook, livePrediction: livePrediction,
    clockPosition: clockPosition, decimalOdds: decimalOdds, readOdds: readOdds, readEvent: readEvent, predict: predict,
    percent: percent, feedDay: feedDay, shownMatches: shownMatches };
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = tools;
    return;
  }

  const setup = JSON.parse(document.getElementById('live-setup').textContent);
  const board = document.getElementById('live-board');
  const stamp = document.getElementById('live-stamp');
  const store = setup.competitions.map(function (c) { return { info: c, matches: [], states: new Map(), days: new Map(), failed: false, missing: false }; });
  let timer = null;
  let busy = false;

  function load(url) {
    const stop = new AbortController();
    const alarm = setTimeout(function () { stop.abort(); }, TIMEOUT);
    return fetch(url, { signal: stop.signal, credentials: 'omit', referrerPolicy: 'no-referrer' }).then(function (r) {
      if (!r.ok) throw new Error('status ' + r.status);
      return r.json();
    }).finally(function () { clearTimeout(alarm); });
  }

  function make(tag, css, text) {
    const node = document.createElement(tag);
    if (css) node.className = css;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function row(label, values, css) {
    const line = make('tr', css);
    line.appendChild(make('td', 'team', label));
    [2, 1, 0].forEach(function (i) { line.appendChild(make('td', '', values[i])); });
    return line;
  }

  function bar(chances) {
    const box = make('div', 'prob3');
    [[2, 'win'], [1, 'draw'], [0, 'loss']].forEach(function (part) {
      const piece = make('b');
      piece.style.width = (chances[part[0]] * 100).toFixed(1) + '%';
      piece.style.background = 'var(--' + part[1] + ')';
      box.appendChild(piece);
    });
    return box;
  }

  function redNote(state, match) {
    return [[match.home, state.reds[0]], [match.away, state.reds[1]]].filter(function (p) { return p[1]; })
      .map(function (p) { return p[0] + ': ' + p[1] + (p[1] > 1 ? ' red cards' : ' red card'); }).join('. ');
  }

  function card(match, state) {
    const prior = [match.away_win, match.draw, match.home_win];
    const now = predict(setup.model, match, state);
    const playing = state && state.stage === 'in' && !state.broken;
    const scored = state && !state.broken && state.stage !== 'pre' && state.score.every(Number.isFinite);
    const box = make('article', 'live-card' + (playing ? ' on' : ''));
    const top = make('div', 'live-top');
    top.appendChild(make('span', 'live-teams', match.home + (scored ? ' ' + state.score[0] + '\u2013' + state.score[1] + ' ' : ' v ') + match.away));
    let when = new Date(match.kickoff_utc).toLocaleString([], { weekday: 'short', hour: '2-digit', minute: '2-digit', day: 'numeric', month: 'short' });
    if (state && state.broken) when = state.note;
    else if (playing) when = state.halfTime ? 'Half-time' : (state.period > 2 ? 'Extra time' : state.clock);
    else if (scored) when = 'Full time';
    else if (Date.parse(match.kickoff_utc) < Date.now()) when = 'Started, no live data';
    top.appendChild(make('span', playing ? 'live-clock' : 'muted', when));
    box.appendChild(top);
    if (playing && redNote(state, match)) box.appendChild(make('div', 'stake', redNote(state, match)));
    box.appendChild(bar(now || prior));
    const table = make('table', 'live-table');
    const head = make('tr');
    ['', 'Home', 'Draw', 'Away'].forEach(function (t, i) { head.appendChild(make('th', i ? '' : 'team', t)); });
    const thead = make('thead');
    thead.appendChild(head);
    table.appendChild(thead);
    const body = make('tbody');
    if (now) body.appendChild(row('Our live prediction', now.map(percent), 'strong'));
    body.appendChild(row('Our prediction before kick-off', prior.map(percent), now ? '' : 'strong'));
    if (state && state.odds && state.stage !== 'post' && !state.broken) {
      body.appendChild(row(state.odds.name + (playing ? ' live odds' : ' odds'), state.odds.prices.map(function (p) { return p.toFixed(2); })));
      body.appendChild(row('Chance those odds imply', state.odds.chances.map(percent)));
    }
    table.appendChild(body);
    box.appendChild(table);
    if (playing && !now) box.appendChild(make('div', 'stake', state.period > 2 ? 'Our predictions cover the first 90 minutes only.' : 'The match clock is not available, so there is no live prediction right now.'));
    if (playing && !state.odds) box.appendChild(make('div', 'stake', 'No live odds at the moment.'));
    return box;
  }

  function draw() {
    const now = Date.now();
    const groups = { live: [], next: [], done: [] };
    store.forEach(function (c) {
      const shown = shownMatches(c.matches, now);
      shown.forEach(function (m) {
        const state = c.states.get(m);
        const late = now - Date.parse(m.kickoff_utc);
        const group = state && state.stage === 'in' && !state.broken ? 'live' : ((state && (state.stage === 'post' || state.broken)) || late > LONGEST_MATCH ? 'done' : 'next');
        if (group === 'done' && !state) return;
        groups[group].push({ league: c.info.name, match: m, state: state, at: Date.parse(m.kickoff_utc) });
      });
    });
    const page = document.createDocumentFragment();
    [['live', 'In play'], ['next', 'Coming up'], ['done', 'Finished']].forEach(function (part) {
      const items = groups[part[0]].sort(function (a, b) { return part[0] === 'done' ? b.at - a.at : a.at - b.at; });
      if (!items.length && part[0] !== 'live') return;
      page.appendChild(make('h2', '', part[1]));
      if (!items.length) page.appendChild(make('p', 'muted', 'No matches in play right now.'));
      const leagues = Array.from(new Set(items.map(function (i) { return i.league; })));
      leagues.forEach(function (league) {
        page.appendChild(make('h3', 'live-league', league));
        const grid = make('div', 'live-grid');
        items.filter(function (i) { return i.league === league; }).forEach(function (i) { grid.appendChild(card(i.match, i.state)); });
        page.appendChild(grid);
      });
    });
    board.replaceChildren(page);
    const failed = store.filter(function (c) { return c.failed; }).map(function (c) { return c.info.name; });
    const missing = store.filter(function (c) { return c.missing; }).map(function (c) { return c.info.name; });
    const notes = ['Checked at ' + new Date(now).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }) + '.'];
    if (failed.length) notes.push('Live data is unavailable for ' + failed.join(', ') + '; the figures shown there may be old.');
    if (missing.length) notes.push('Predictions could not be loaded for ' + missing.join(', ') + '.');
    stamp.textContent = notes.join(' ');
  }

  function urgent(c, now) {
    return shownMatches(c.matches, now).some(function (m) {
      const state = c.states.get(m);
      const at = Date.parse(m.kickoff_utc);
      if (state && state.stage === 'in') return true;
      if (state && (state.stage === 'post' || state.broken)) return false;
      return at - now < SOON && now - at < LONGEST_MATCH;
    });
  }

  function refresh(c, now) {
    const days = new Map();
    shownMatches(c.matches, now).forEach(function (m) {
      const day = feedDay(Date.parse(m.kickoff_utc));
      days.set(day, (days.get(day) || []).concat([m]));
    });
    const hot = urgent(c, now);
    const jobs = Array.from(days.keys()).filter(function (day) {
      const checked = c.days.get(day) || 0;
      const busyDay = hot && days.get(day).some(function (m) {
        const state = c.states.get(m);
        return !(state && state.stage === 'post') && Date.parse(m.kickoff_utc) - now < SOON;
      });
      return now - checked >= (busyDay ? LIVE_WAIT : QUIET_WAIT) - 1000;
    }).map(function (day) {
      return load(FEED + c.info.feed + '/scoreboard?dates=' + day).then(function (data) {
        if (!data || !Array.isArray(data.events)) throw new Error('unexpected feed');
        data.events.forEach(function (event) {
          const state = readEvent(event);
          const match = state && findMatch(state.home, state.away, state.kickoff, c.matches, c.info.aliases);
          if (match) c.states.set(match, state);
        });
        c.days.set(day, now);
        return true;
      }).catch(function () { return false; });
    });
    return Promise.all(jobs).then(function (results) { if (results.length) c.failed = results.includes(false); });
  }

  function cycle() {
    if (busy) return;
    clearTimeout(timer);
    if (document.hidden) return;
    busy = true;
    const now = Date.now();
    Promise.all(store.map(function (c) { return refresh(c, now); })).then(draw).finally(function () {
      busy = false;
      const wait = store.some(function (c) { return urgent(c, Date.now()); }) ? LIVE_WAIT : QUIET_WAIT;
      timer = setTimeout(cycle, wait);
    });
  }

  Promise.all(store.map(function (c) {
    return load(c.info.data).then(function (data) {
      c.matches = data.matches.filter(function (m) { return m.expected_goals && Number.isFinite(Date.parse(m.kickoff_utc)); });
    }).catch(function () { c.missing = true; });
  })).then(function () {
    draw();
    cycle();
  });
  document.addEventListener('visibilitychange', cycle);
}());
