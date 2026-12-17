import { openRecording } from "../app/session";
import { isLabMode } from "../lab/labMode";
import { Gallery, useGalleryIndex } from "./Gallery";
import { OpenFileButton } from "./OpenFile";
import { SavedFiles, useSavedFiles } from "./SavedFiles";
import "./landing.css";

export function Landing() {
  const entries = useGalleryIndex();
  const saved = useSavedFiles(entries);
  return (
    <div className="landing">
      <header className="l-header">
        <a className="l-brand" href="#/">
          NEURAL ATLAS
        </a>
        <nav>
          <a href="#examples">Examples</a>
          <a href="#/docs">Docs</a>
        </nav>
        <span className="muted small push">
          Runs in your browser · nothing is uploaded
        </span>
      </header>
      <main className="l-main">
        <section className="hero">
          <div className="kicker">
            <span className="accent">&gt;</span> Recorded language-model
            activity
          </div>
          <h1 className="title">An atlas of what a language model computes.</h1>
          <p>
            Open a recorded inference run and explore it like a map: zoom from
            the whole network down to a single neuron, then replay how its
            activity changed as the model read a prompt and wrote its answer.
          </p>
          <div className="muted small">
            Shows recorded activations, not explanations or causes.
          </div>
        </section>
        <section className="entries">
          <div className="card">
            <h2>Explore a recording</h2>
            <p className="muted">
              Open a <code>.natlas</code> file or pick an example. No install,
              no account, no server: the file never leaves your browser.
            </p>
            <div className="dropzone">
              <span className="muted">
                Drop a .natlas file anywhere on this page
              </span>
              <div className="row">
                <OpenFileButton className="btn primary">
                  Open file…
                </OpenFileButton>
                <a className="btn" href="#examples">
                  Browse examples
                </a>
              </div>
            </div>
          </div>
          <div className="card">
            <h2>Run your own model</h2>
            <p className="muted">
              Capture a new recording on your own machine with a small open
              model. Needs Python and PyTorch; inference never leaves your
              computer.
            </p>
            <div className="row">
              {isLabMode() ? (
                <a className="btn primary" href="#/lab">
                  Open the local lab
                </a>
              ) : (
                <>
                  <a className="btn" href="#/docs/local-lab">
                    Local lab
                  </a>
                  <span className="muted small">
                    Needs the free local runtime — see how
                  </span>
                </>
              )}
            </div>
          </div>
        </section>
        <section id="examples" className="examples">
          <h2>Example recordings</h2>
          {entries === null ? (
            <p className="muted">Loading examples…</p>
          ) : entries.length === 0 ? (
            <p className="muted">No examples are available.</p>
          ) : (
            <Gallery
              entries={entries}
              saved={saved.sizes}
              onOpen={(src) => void openRecording(src)}
            />
          )}
          <SavedFiles saved={saved} />
        </section>
      </main>
      <footer className="l-footer muted small">
        <span>Neural Atlas</span>
        <span>Local-first · no account · no telemetry</span>
      </footer>
    </div>
  );
}
