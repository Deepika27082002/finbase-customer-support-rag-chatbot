function SourceList({ sources }) {
  if (!sources || sources.length === 0) {
    return null;
  }

  return (
    <div className="sources">
      <span className="sources-label">Sources</span>

      <div className="sources-list">
        {sources.map((source, index) => (
          <div
            className="source-chip"
            key={`${source.source}-${source.page}-${index}`}
          >
            <svg
              width="12"
              height="12"
              viewBox="0 0 16 16"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.5"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <path d="M9.5 2H4a1 1 0 0 0-1 1v10a1 1 0 0 0 1 1h8a1 1 0 0 0 1-1V5.5L9.5 2Z" />
              <path d="M9.5 2v3.5H13" />
            </svg>

            <span className="source-name">{source.source}</span>
            <span className="source-sep" aria-hidden="true">
              /
            </span>
            <span className="source-page">p. {source.page}</span>

            {source.category && (
              <>
                <span className="source-sep" aria-hidden="true">
                  ·
                </span>
                <span className="source-category">{source.category}</span>
              </>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}

export default SourceList;
