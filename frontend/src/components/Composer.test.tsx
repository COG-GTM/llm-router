import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Composer, MAX_MESSAGE_CHARS } from "./Composer";

const send = vi.fn();
vi.mock("../state/store", () => ({
  useApp: () => ({ state: { pending: false, selectedId: "c1" }, actions: { send } }),
}));

describe("Composer", () => {
  beforeEach(() => send.mockClear());

  it("keeps an over-limit draft intact and refuses to send it", () => {
    render(<Composer />);
    const input = screen.getByTestId("composer-input") as HTMLTextAreaElement;
    const text = "x".repeat(MAX_MESSAGE_CHARS + 1);
    fireEvent.change(input, { target: { value: text } });
    expect(input.value).toBe(text);
    expect(screen.getByTestId("composer-limit")).toBeInTheDocument();
    expect(screen.getByTestId("composer-send")).toBeDisabled();
    fireEvent.keyDown(input, { key: "Enter" });
    expect(send).not.toHaveBeenCalled();
  });

  it("counts code points like the backend, so astral characters at the limit are allowed", () => {
    render(<Composer />);
    const input = screen.getByTestId("composer-input");
    fireEvent.change(input, { target: { value: "😀".repeat(MAX_MESSAGE_CHARS) } });
    expect(screen.queryByTestId("composer-limit")).toBeNull();
    fireEvent.click(screen.getByTestId("composer-send"));
    expect(send).toHaveBeenCalledTimes(1);
  });
});
