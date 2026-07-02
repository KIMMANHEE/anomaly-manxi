import ChatPanel from "./components/ChatPanel";
import HeatmapViewer from "./components/HeatmapViewer";
import ImageViewer from "./components/ImageViewer";
import RoiViewer from "./components/RoiViewer";
import SubpixelViewer from "./components/SubpixelViewer";

export default function App() {
  return (
    <div className="app">
      <header className="app-header">
        anomaly-manxi · 대화형 산업 이미지 결함 검사
        <span className="badge">Phase 1 · mock</span>
      </header>
      <div className="app-grid">
        <div className="col col-left">
          <ImageViewer slot="inspection" title="검사 이미지 (좌측 상단)" />
          <SubpixelViewer title="학습 이미지 (좌측 하단)" />
        </div>
        <div className="col col-center">
          <ChatPanel />
        </div>
        <div className="col col-right">
          <RoiViewer />
          <HeatmapViewer />
        </div>
      </div>
    </div>
  );
}
