import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./app/fonts";
import "./app/theme.css";
import { App } from "./app/App";
import { prewarmWorker } from "./trace/provider";
import { installDebug } from "./app/debug";

installDebug();
prewarmWorker();

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
