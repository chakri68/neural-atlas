/** Placeholder for the contextual help links added with the docs (Task 8). */
export function HelpLink({
  page,
  children,
}: {
  page: string;
  children: string;
}) {
  return (
    <a className="help-link" href={`#/docs/${page}`}>
      {children}
    </a>
  );
}
