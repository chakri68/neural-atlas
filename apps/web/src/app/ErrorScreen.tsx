import "../landing/landing.css";

export function ErrorScreen({
  message,
  details,
  name,
}: {
  message: string;
  details: string[];
  name?: string;
}) {
  return (
    <div className="error-screen">
      <div className="error-box" role="alert">
        <h1>{message}</h1>
        {name ? <div className="muted small">{name}</div> : null}
        {details.length > 0 ? (
          <details>
            <summary>Details</summary>
            <ul>
              {details.map((d, i) => (
                <li key={i}>{d}</li>
              ))}
            </ul>
          </details>
        ) : null}
        <div className="row">
          <a className="btn" href="#/">
            Back to start
          </a>
        </div>
      </div>
    </div>
  );
}

export function LoadingScreen({
  name,
  progress,
  onCancel,
}: {
  name: string;
  progress: number | null;
  onCancel(): void;
}) {
  return (
    <div className="error-screen">
      <div className="error-box" role="status">
        <div>
          Opening <b>{name}</b>…
        </div>
        <div
          className={`progress${progress === null ? " indeterminate" : ""}`}
          role="progressbar"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={
            progress === null ? undefined : Math.round(progress * 100)
          }
        >
          <i
            style={
              progress === null ? undefined : { width: `${progress * 100}%` }
            }
          />
        </div>
        <div className="row">
          <button type="button" className="btn" onClick={onCancel}>
            Cancel
          </button>
        </div>
      </div>
    </div>
  );
}
