import { createRoot } from "react-dom/client";
import { App } from "./App";
import "./styles/index.css";

// No StrictMode: the overlay scripts and the drive loop are module singletons that attach to the DOM once.
createRoot(document.getElementById("root")!).render(<App />);
