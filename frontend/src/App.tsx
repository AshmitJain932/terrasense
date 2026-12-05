import { lazy, Suspense } from "react";
import { Navigate, Route, Routes } from "react-router-dom";
import Layout from "./components/Layout";
import { auth } from "./lib/api";
import { ScopeProvider } from "./lib/scope";
import Login from "./pages/Login";
import { Spinner } from "./components/ui";

const Assistant = lazy(() => import("./pages/Assistant"));
const Dashboard = lazy(() => import("./pages/Dashboard"));
const Models = lazy(() => import("./pages/Models"));
const Reports = lazy(() => import("./pages/Reports"));
const Temporal = lazy(() => import("./pages/Temporal"));
const Verify = lazy(() => import("./pages/Verify"));
const Workspace = lazy(() => import("./pages/Workspace"));

function Private() {
  if (!auth.token) return <Navigate to="/login" replace />;
  return <ScopeProvider><Suspense fallback={<div className="p-6"><Spinner /></div>}><Layout /></Suspense></ScopeProvider>;
}

export default function App() {
  return (
    <Routes>
      <Route path="/login" element={<Login />} />
      <Route element={<Private />}>
        <Route index element={<Dashboard />} />
        <Route path="workspace" element={<Workspace />} />
        <Route path="temporal" element={<Temporal />} />
        <Route path="verify" element={<Verify />} />
        <Route path="assistant" element={<Assistant />} />
        <Route path="reports" element={<Reports />} />
        <Route path="models" element={<Models />} />
      </Route>
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}
