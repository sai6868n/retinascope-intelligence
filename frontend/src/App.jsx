import { useState } from 'react'
import AnalysisRail from './components/AnalysisRail'
import Dashboard from './pages/Dashboard'
import Workstation from './pages/Workstation'

export default function App() {
  const [view, setView] = useState('dashboard') // 'dashboard' | 'workstation'
  const [activeStage, setActiveStage] = useState('input')
  // Real per-screening progress, reported by Workstation as each stage
  // actually completes (quality gate, then classification/segmentation) —
  // not a static guess at what the pipeline "should" look like.
  const [completedStages, setCompletedStages] = useState([])

  return (
    <div className="app-shell">
      <AnalysisRail
        activeStage={view === 'workstation' ? activeStage : 'input'}
        completedStages={view === 'workstation' ? completedStages : []}
        onSelect={(stage) => {
          setActiveStage(stage)
          setView('workstation')
        }}
      />
      <main className="app-main">
        {view === 'dashboard' ? (
          <Dashboard
            onStartScreening={() => setView('workstation')}
            onOpenScreening={() => setView('workstation')}
          />
        ) : (
          <Workstation
            onBackToDashboard={() => setView('dashboard')}
            onStageProgress={setCompletedStages}
            activeStage={activeStage}
          />
        )}
      </main>

      <style>{`
        .app-shell { display: flex; height: 100vh; overflow: hidden; }
        .app-main { flex: 1; overflow-y: auto; }
      `}</style>
    </div>
  )
}
