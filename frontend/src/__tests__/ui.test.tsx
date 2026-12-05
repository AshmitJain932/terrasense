import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { TrustAxes } from "../components/ui";

describe("TrustAxes", () => {
  it("shows the three trust axes separately, with their values", () => {
    render(<TrustAxes conf={0.42} eq={0.81} level="high" assessment="insufficient_evidence" review="pending" />);
    expect(screen.getByText("Model confidence")).toBeTruthy();
    expect(screen.getByText("Evidence quality")).toBeTruthy();
    expect(screen.getByText("Verification status")).toBeTruthy();
    expect(screen.getByText("0.42")).toBeTruthy();
    expect(screen.getByText("0.81")).toBeTruthy();
    expect(screen.getByText("Insufficient evidence")).toBeTruthy();
    expect(screen.getByText("Pending review")).toBeTruthy();
  });
});
