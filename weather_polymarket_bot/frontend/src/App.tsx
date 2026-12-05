import { Routes, Route } from 'react-router-dom';
import Layout from './components/Layout';
import OverviewPage from './pages/OverviewPage';
import TrustDashboardPage from './pages/TrustDashboardPage';
import MarketsPage from './pages/MarketsPage';
import PerformancePage from './pages/PerformancePage';

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<OverviewPage />} />
        <Route path="trust" element={<TrustDashboardPage />} />
        <Route path="markets" element={<MarketsPage />} />
        <Route path="performance" element={<PerformancePage />} />
      </Route>
    </Routes>
  );
}
