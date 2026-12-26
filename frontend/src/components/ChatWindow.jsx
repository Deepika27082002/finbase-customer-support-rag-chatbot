import { useEffect, useRef, useState } from "react";
import ChatMessage from "./ChatMessage";
import ChatInput from "./ChatInput";

const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000/chat";

const STARTER_PROMPTS = [
  {
    topic: "Fixed Deposits",
    text: "What is the minimum deposit required to open a fixed deposit?",
  },
  {
    topic: "Credit Cards",
    text: "What cashback and lounge benefits come with the FinBase Luxe Card?",
  },
  {
    topic: "Savings Accounts",
    text: "How can I open a savings account with FinBase?",
  },
  {
    topic: "Security & Fraud",
    text: "What is my liability if I report an unauthorized transaction within three days?",
  },
];

function ChatWindow() {
  const [messages, setMessages] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [lastQuestion, setLastQuestion] = useState("");
  const [sessionId, setSessionId] = useState(0);
  const abortRef = useRef(null);
  const scrollRef = useRef(null);
  const endRef = useRef(null);

  useEffect(() => {
    if (messages.length > 0 || loading || error) {
      endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
    }
  }, [messages, loading, error]);

  useEffect(() => {
    return () => abortRef.current?.abort();
  }, []);

  const sendMessage = async (rawQuestion, isRetry = false) => {
    const question = rawQuestion.trim();
    if (!question || loading) return;

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    if (!isRetry) {
      setMessages((prev) => [...prev, { role: "user", content: question }]);
    }

    setLastQuestion(question);
    setLoading(true);
    setError("");

    try {
      const response = await fetch(API_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }),
        signal: controller.signal,
      });

      if (!response.ok) {
        throw new Error(`Request failed (${response.status})`);
      }

      const data = await response.json();

      if (controller.signal.aborted) return;

      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: data.answer,
          sources: data.sources || [],
          answerable: data.answerable,
        },
      ]);
      setLastQuestion("");
    } catch (err) {
      if (err.name === "AbortError") return;
      console.error("Chat API error:", err);
      setError(
        "Couldn't reach the support service. Check that the backend is running on port 8000."
      );
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
        setLoading(false);
      }
    }
  };

  const resetChat = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    setMessages([]);
    setError("");
    setLastQuestion("");
    setLoading(false);
    setSessionId((id) => id + 1);
    scrollRef.current?.scrollTo({ top: 0 });
  };

  return (
    <div className="chat-shell">
      <header className="chat-header">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            FB
          </div>
          <span className="brand-name">FinBase</span>
          <span className="brand-divider" aria-hidden="true" />
          <span className="brand-section">Customer Support</span>
        </div>

        <button
          type="button"
          className="reset-button"
          onClick={resetChat}
        >
          <svg
            width="13"
            height="13"
            viewBox="0 0 16 16"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.6"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <path d="M2.5 8a5.5 5.5 0 1 0 1.6-3.9L2.5 5.7" />
            <path d="M2.5 2.5v3.2h3.2" />
          </svg>
          New chat
        </button>
      </header>

      <main className="chat-scroll" ref={scrollRef}>
        <div className="chat-column">
          {messages.length === 0 ? (
            <section className="welcome">
              <h1 className="welcome-title">How can we help?</h1>
              <p className="welcome-copy">
                Ask about savings accounts, fixed deposits, credit cards, loans,
                or account security. Answers are pulled directly from FinBase
                policy documents with citations.
              </p>

              <div className="prompt-grid">
                {STARTER_PROMPTS.map((item) => (
                  <button
                    key={item.text}
                    type="button"
                    className="prompt-card"
                    disabled={loading}
                    onClick={() => sendMessage(item.text)}
                  >
                    <span className="prompt-topic">{item.topic}</span>
                    <span className="prompt-text">{item.text}</span>
                  </button>
                ))}
              </div>
            </section>
          ) : (
            <div className="thread">
              {messages.map((message, index) => (
                <ChatMessage key={index} message={message} />
              ))}
            </div>
          )}

          {loading && (
            <div className="pending-row" role="status" aria-live="polite">
              <div className="assistant-mark" aria-hidden="true">
                FB
              </div>
              <span className="pending-text">
                Checking policy documents
                <span className="pending-dots" aria-hidden="true">
                  <span />
                  <span />
                  <span />
                </span>
              </span>
            </div>
          )}

          {error && (
            <div className="error-banner" role="alert">
              <span>{error}</span>
              {lastQuestion && (
                <button
                  type="button"
                  className="retry-button"
                  onClick={() => sendMessage(lastQuestion, true)}
                  disabled={loading}
                >
                  Retry
                </button>
              )}
            </div>
          )}

          <div ref={endRef} />
        </div>
      </main>

      <ChatInput key={sessionId} onSend={sendMessage} disabled={loading} />
    </div>
  );
}

export default ChatWindow;
