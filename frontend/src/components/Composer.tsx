import { useState } from "react";
import type { KeyboardEvent } from "react";
import { useApp } from "../state/store";

export const MAX_MESSAGE_CHARS = 32_000;

export function Composer() {
  const { state, actions } = useApp();
  const [text, setText] = useState("");
  const disabled = state.pending || state.selectedId == null;
  // Count code points to match the backend's `len(str)` check.
  const length = [...text].length;
  const tooLong = length > MAX_MESSAGE_CHARS;

  const send = () => {
    if (disabled || tooLong || !text.trim()) return;
    void actions.send(text);
    setText("");
  };

  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      send();
    }
  };

  return (
    <div className="composer">
      <textarea
        className="composer-input"
        data-testid="composer-input"
        placeholder="Send a message…"
        value={text}
        disabled={disabled}
        aria-invalid={tooLong}
        onChange={(event) => setText(event.target.value)}
        onKeyDown={onKeyDown}
        rows={1}
      />
      <button
        className="composer-send"
        data-testid="composer-send"
        disabled={disabled || tooLong}
        onClick={send}
      >
        Send
      </button>
      {tooLong && (
        <div className="composer-limit" role="alert" data-testid="composer-limit">
          Message too long ({length.toLocaleString()}/{MAX_MESSAGE_CHARS.toLocaleString()} characters)
        </div>
      )}
    </div>
  );
}
