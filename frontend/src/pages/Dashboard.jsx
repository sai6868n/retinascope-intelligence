import { mockStats, mockRecentScreenings, DR_LEVELS } from '../data/mockData'

function levelColor(level) {
  if (level === null || level === undefined) return 'var(--text-faint)'
  if (level >= 2) return 'var(--rust)'
  if (level === 1) return 'var(--amber)'
  return 'var(--moss)'
}

export default function Dashboard({ onStartScreening, onOpenScreening }) {
  return (
    <div className="dash">
      <header className="dash-header">
        <div>
          <h1>Screening Observatory</h1>
          <p className="dash-sub mono">AI-ASSISTED DR SCREENING · TODAY, 11 SEP 2026</p>
        </div>
        <button className="btn-primary" onClick={onStartScreening}>
          <svg width="15" height="15" viewBox="0 0 15 15" fill="none"><circle cx="7.5" cy="7.5" r="6" stroke="currentColor" strokeWidth="1.3" /><circle cx="7.5" cy="7.5" r="1.6" fill="currentColor" /></svg>
          Begin new screening
        </button>
      </header>

      <div className="dash-grid">
        {/* Left: hero retinal motif */}
        <div className="panel hero-panel">
          <svg viewBox="0 0 320 320" className="hero-scan">
            <defs>
              <radialGradient id="scanGlow" cx="50%" cy="50%" r="50%">
                <stop offset="0%" stopColor="#E8734A" stopOpacity="0.35" />
                <stop offset="60%" stopColor="#E8734A" stopOpacity="0.06" />
                <stop offset="100%" stopColor="#E8734A" stopOpacity="0" />
              </radialGradient>
            </defs>
            <circle cx="160" cy="160" r="148" fill="url(#scanGlow)" />
            <circle cx="160" cy="160" r="118" fill="none" stroke="var(--line-hair)" strokeWidth="1" />
            <circle cx="160" cy="160" r="86" fill="none" stroke="var(--line-hair)" strokeWidth="1" strokeDasharray="2 4" />
            {/* vessel-like branching strokes */}
            <g stroke="var(--coral)" strokeWidth="1.4" fill="none" opacity="0.75">
              <path d="M160 160 C 130 130, 95 118, 60 96" />
              <path d="M160 160 C 128 150, 90 150, 55 158" />
              <path d="M160 160 C 190 130, 225 118, 258 100" />
              <path d="M160 160 C 195 175, 232 178, 262 190" />
              <path d="M160 160 C 145 195, 130 230, 110 262" />
              <path d="M160 160 C 178 198, 195 228, 222 256" />
            </g>
            <circle cx="160" cy="160" r="14" fill="var(--coral)" opacity="0.9" />
            <circle cx="160" cy="160" r="4" fill="var(--surface-void)" />
            {/* orbiting scan ring */}
            <circle cx="160" cy="160" r="140" fill="none" stroke="var(--cyan)" strokeWidth="1" strokeDasharray="1 7" opacity="0.6" />
          </svg>
          <div className="hero-caption">
            <span className="mono hero-tag">OD · 4288×2848</span>
            <span className="mono hero-tag">FOV 45°</span>
          </div>
        </div>

        {/* Right: instrument readouts */}
        <div className="panel readout-panel">
          <div className="readout-row">
            <span className="readout-val">{mockStats.totalScreenings}</span>
            <span className="readout-label">Total screenings</span>
          </div>
          <div className="readout-divider" />
          <div className="readout-row">
            <span className="readout-val" style={{ color: 'var(--rust)' }}>{mockStats.referableCases}</span>
            <span className="readout-label">Referable cases</span>
          </div>
          <div className="readout-divider" />
          <div className="readout-row">
            <span className="readout-val">{mockStats.screenedToday}</span>
            <span className="readout-label">Screened today</span>
          </div>
          <div className="readout-divider" />
          <div className="readout-row">
            <span className="readout-val" style={{ color: 'var(--amber)' }}>{mockStats.ungradableImages}</span>
            <span className="readout-label">Ungradable images</span>
          </div>
          <div className="readout-divider" />
          <div className="readout-row">
            <span className="readout-val mono">{(mockStats.avgConfidence * 100).toFixed(1)}%</span>
            <span className="readout-label">Avg. model confidence</span>
          </div>
          <div className="readout-divider" />
          <div className="readout-row">
            <span className="readout-val mono">{mockStats.avgProcessingSec}s</span>
            <span className="readout-label">Avg. processing time</span>
          </div>
        </div>
      </div>

      <div className="dash-grid-2">
        {/* Recent screening stream */}
        <div className="panel">
          <div className="panel-title-row">
            <h2>Screening stream</h2>
            <span className="mono link-quiet">View all</span>
          </div>
          <div className="stream">
            {mockRecentScreenings.map((s) => (
              <button key={s.id} className="stream-row" onClick={() => onOpenScreening?.(s.id)}>
                <span className="stream-dot" style={{ background: levelColor(s.level) }} />
                <span className="stream-id mono">{s.id}</span>
                <span className="stream-eye mono">{s.eye}</span>
                <span className="stream-time mono">{s.time}</span>
                <span className="stream-status">
                  {s.quality === 'ungradable'
                    ? <span className="tag tag-muted">Ungradable</span>
                    : s.referable
                      ? <span className="tag tag-rust">Level {s.level} · Referable</span>
                      : <span className="tag tag-moss">Level {s.level} · Non-referable</span>}
                </span>
              </button>
            ))}
          </div>
        </div>

        {/* DR severity scale + system status stacked */}
        <div className="dash-side">
          <div className="panel">
            <h2>DR severity scale</h2>
            <div className="scale">
              {DR_LEVELS.map((l) => (
                <div key={l.level} className="scale-tick">
                  <div className="scale-dot" style={{
                    background: l.level === 0 ? 'var(--moss)' : l.level <= 1 ? 'var(--amber)' : 'var(--rust)',
                    opacity: l.level === 2 ? 1 : 0.45,
                    transform: l.level === 2 ? 'scale(1.25)' : 'scale(1)',
                  }} />
                  <span className="scale-label mono">{l.level}</span>
                </div>
              ))}
            </div>
            <p className="scale-caption mono">Referable threshold: Level 2+</p>
          </div>

          <div className="panel">
            <h2>System status</h2>
            <ul className="status-list">
              <li><span className="status-dot ok" />AI models — loaded (mock)</li>
              <li><span className="status-dot ok" />Screening store — connected</li>
              <li><span className="status-dot ok" />Storage — available</li>
            </ul>
          </div>
        </div>
      </div>

      <style>{`
        .dash { padding: 26px 30px 40px; max-width: 1180px; }
        .dash-header { display: flex; align-items: flex-start; justify-content: space-between; margin-bottom: 22px; }
        .dash-header h1 { font-size: 21px; margin: 0 0 4px; font-weight: 600; }
        .dash-sub { font-size: 10.5px; color: var(--text-faint); letter-spacing: 0.1em; margin: 0; }
        .btn-primary {
          all: unset; cursor: pointer; display: inline-flex; align-items: center; gap: 8px;
          background: var(--coral); color: #1a0f08; font-weight: 600; font-size: 13px;
          padding: 10px 16px; border-radius: var(--radius-md);
        }
        .btn-primary:hover { filter: brightness(1.08); }
        .panel { background: var(--surface-panel); border: 1px solid var(--line-hair); border-radius: var(--radius-md); padding: 18px 20px; }
        .panel h2 { font-size: 12.5px; font-weight: 600; margin: 0 0 14px; color: var(--text-primary); }
        .dash-grid { display: grid; grid-template-columns: 320px 1fr; gap: 14px; margin-bottom: 14px; }
        .hero-panel { display: flex; flex-direction: column; align-items: center; justify-content: center; position: relative; }
        .hero-scan { width: 100%; max-width: 260px; }
        .hero-caption { position: absolute; bottom: 14px; left: 20px; right: 20px; display: flex; justify-content: space-between; }
        .hero-tag { font-size: 9.5px; color: var(--text-faint); }
        .readout-panel { display: flex; flex-direction: column; justify-content: center; }
        .readout-row { display: flex; align-items: baseline; gap: 12px; padding: 9px 2px; }
        .readout-val { font-size: 22px; font-weight: 600; min-width: 76px; }
        .readout-label { font-size: 12.5px; color: var(--text-muted); }
        .readout-divider { height: 1px; background: var(--line-hair); }
        .dash-grid-2 { display: grid; grid-template-columns: 1fr 320px; gap: 14px; }
        .dash-side { display: flex; flex-direction: column; gap: 14px; }
        .panel-title-row { display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; }
        .panel-title-row h2 { margin: 0; }
        .link-quiet { font-size: 10.5px; color: var(--cyan); cursor: pointer; }
        .stream { display: flex; flex-direction: column; }
        .stream-row {
          all: unset; cursor: pointer; display: grid;
          grid-template-columns: 10px 74px 36px 84px 1fr;
          align-items: center; gap: 12px;
          padding: 10px 6px; border-top: 1px solid var(--line-hair);
          font-size: 12.5px;
        }
        .stream-row:first-child { border-top: none; }
        .stream-row:hover { background: var(--surface-raised); }
        .stream-dot { width: 7px; height: 7px; border-radius: 50%; }
        .stream-id { color: var(--text-primary); }
        .stream-eye, .stream-time { color: var(--text-faint); font-size: 11px; }
        .stream-status { text-align: right; }
        .tag { font-size: 10.5px; padding: 3px 8px; border-radius: 20px; font-family: var(--font-mono); }
        .tag-rust { background: #C9503B22; color: var(--rust); }
        .tag-moss { background: #5FAE7222; color: var(--moss); }
        .tag-muted { background: var(--surface-raised); color: var(--text-faint); }
        .scale { display: flex; justify-content: space-between; padding: 0 4px; }
        .scale-tick { display: flex; flex-direction: column; align-items: center; gap: 6px; }
        .scale-dot { width: 12px; height: 12px; border-radius: 50%; transition: all .2s; }
        .scale-label { font-size: 10px; color: var(--text-faint); }
        .scale-caption { font-size: 10px; color: var(--text-faint); margin: 14px 0 0; }
        .status-list { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 10px; font-size: 12px; color: var(--text-muted); }
        .status-dot { display: inline-block; width: 6px; height: 6px; border-radius: 50%; margin-right: 8px; }
        .status-dot.ok { background: var(--moss); }
      `}</style>
    </div>
  )
}
