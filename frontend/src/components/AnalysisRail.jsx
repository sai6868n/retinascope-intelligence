import { PIPELINE_STAGES } from '../data/mockData'

/**
 * The Analysis Rail communicates a diagnostic workflow, not a page list.
 * Checkpoints connected by a thin vertical line; the active stage
 * expands and completed stages fill solid.
 */
export default function AnalysisRail({ activeStage, completedStages = [], onSelect, brand }) {
  return (
    <nav className="rail">
      <div className="rail-brand">
        <div className="rail-brand-mark" aria-hidden="true">
          <svg width="26" height="26" viewBox="0 0 26 26">
            <circle cx="13" cy="13" r="11.5" fill="none" stroke="var(--coral)" strokeWidth="1.4" />
            <circle cx="13" cy="13" r="4" fill="var(--coral)" />
            <circle cx="13" cy="13" r="1.3" fill="var(--surface-void)" />
          </svg>
        </div>
        <div>
          <div className="rail-brand-name">RetinaScope</div>
          <div className="rail-brand-sub mono">OBSERVATORY</div>
        </div>
      </div>

      <div className="rail-track">
        <div className="rail-line" aria-hidden="true" />
        {PIPELINE_STAGES.map((stage, i) => {
          const isActive = stage.id === activeStage
          const isDone = completedStages.includes(stage.id)
          return (
            <button
              key={stage.id}
              className={`rail-node ${isActive ? 'is-active' : ''} ${isDone ? 'is-done' : ''}`}
              onClick={() => onSelect?.(stage.id)}
            >
              <span className="rail-checkpoint">
                {isDone && !isActive ? (
                  <svg width="9" height="9" viewBox="0 0 9 9"><path d="M1 4.5L3.3 7 8 1.5" stroke="var(--surface-void)" strokeWidth="1.6" fill="none" /></svg>
                ) : null}
              </span>
              <span className="rail-node-label">{stage.label}</span>
              <span className="rail-node-index mono">{String(i + 1).padStart(2, '0')}</span>
            </button>
          )
        })}
      </div>

      <div className="rail-foot mono">
        v1.0 · rural screening
      </div>

      <style>{`
        .rail {
          width: 208px;
          min-width: 208px;
          height: 100%;
          background: var(--surface-panel);
          border-right: 1px solid var(--line-hair);
          display: flex;
          flex-direction: column;
          padding: 22px 14px 16px;
        }
        .rail-brand { display: flex; align-items: center; gap: 10px; padding: 0 8px 22px; border-bottom: 1px solid var(--line-hair); margin-bottom: 20px; }
        .rail-brand-name { font-weight: 600; font-size: 14.5px; letter-spacing: 0.01em; }
        .rail-brand-sub { font-size: 9.5px; color: var(--text-faint); letter-spacing: 0.14em; margin-top: 1px; }
        .rail-track { position: relative; display: flex; flex-direction: column; flex: 1; }
        .rail-line {
          position: absolute; left: 20px; top: 14px; bottom: 14px; width: 1px;
          background: var(--line-hair);
        }
        .rail-node {
          all: unset;
          position: relative;
          display: flex; align-items: center; gap: 10px;
          padding: 9px 8px;
          border-radius: var(--radius-sm);
          cursor: pointer;
          color: var(--text-muted);
          font-size: 13px;
        }
        .rail-node:hover { background: var(--surface-raised); color: var(--text-primary); }
        .rail-checkpoint {
          width: 15px; height: 15px; min-width: 15px;
          border-radius: 50%;
          border: 1.4px solid var(--line-hair);
          display: flex; align-items: center; justify-content: center;
          background: var(--surface-void);
          z-index: 1;
        }
        .rail-node.is-done .rail-checkpoint { background: var(--moss); border-color: var(--moss); }
        .rail-node.is-active .rail-checkpoint { background: var(--coral); border-color: var(--coral); box-shadow: 0 0 0 3px var(--coral-dim); }
        .rail-node.is-active {
          color: var(--text-primary);
          background: var(--surface-raised);
          font-weight: 600;
        }
        .rail-node-label { flex: 1; text-align: left; }
        .rail-node-index { font-size: 9.5px; color: var(--text-faint); }
        .rail-foot { padding: 10px 8px 0; font-size: 9.5px; color: var(--text-faint); border-top: 1px solid var(--line-hair); margin-top: 8px; }
      `}</style>
    </nav>
  )
}
