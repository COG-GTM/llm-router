import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { Composer, MAX_MESSAGE_CHARS } from "./Composer";

vi.mock("../state/store", () => ({
  useApp: () => ({ state: { pending: false, selectedId: "c1" }, actions: { send: vi.fn() } }),
}));

describe("Composer", () => {
  it("caps the message at the backend's input limit", () => {
    render(<Composer />);
    expect(screen.getByTestId("composer-input")).toHaveAttribute("maxLength", String(MAX_MESSAGE_CHARS));
  });
});
