import SourceList from "./SourceList";

function ChatMessage({ message }) {
  if (message.role === "user") {
    return (
      <div className="message-user">
        <div className="user-bubble">{message.content}</div>
      </div>
    );
  }

  return (
    <article className="message-assistant">
      <div className="assistant-mark" aria-hidden="true">
        FB
      </div>

      <div className="assistant-body">
        <div className="assistant-meta">
          <span className="assistant-name">FinBase Support</span>
          {message.answerable === false && (
            <span className="unanswered-tag">Not in policy docs</span>
          )}
        </div>

        <p className="assistant-text">{message.content}</p>

        <SourceList sources={message.sources} />
      </div>
    </article>
  );
}

export default ChatMessage;
