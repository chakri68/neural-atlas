/** A link into the offline docs: `#/docs/<page>` or `#/docs/<page>/<anchor>`. */
export function HelpLink({
  page,
  anchor,
  label,
  children = "?",
}: {
  page: string;
  anchor?: string;
  /** Accessible name; defaults to the visible text. */
  label?: string;
  children?: string;
}) {
  return (
    <a
      className="help-link"
      href={`#/docs/${page}${anchor ? `/${anchor}` : ""}`}
      aria-label={label}
      title={label}
    >
      {children}
    </a>
  );
}
