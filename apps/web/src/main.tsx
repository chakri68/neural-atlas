import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./app/fonts";
import "./app/theme.css";
import { App } from "./app/App";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
