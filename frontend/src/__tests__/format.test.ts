import { describe, expect, it } from "vitest";
import { ABSTAIN_TEXT, ASSESSMENT_COLOR, ASSESSMENT_GROUP, ASSESSMENT_LABEL, GROUP_COLOR, area, pct } from "../lib/format";

describe("trust display conventions", () => {
  it("uses the exact abstention text required by the product spec", () => {
    expect(ABSTAIN_TEXT).toBe("Insufficient evidence for a reliable conclusion.");
  });
  it("maps every assessment to one of three colour groups and never colours an abstention as a claim", () => {
    for (const a of Object.keys(ASSESSMENT_LABEL)) expect(ASSESSMENT_GROUP[a as keyof typeof ASSESSMENT_GROUP]).toBeDefined();
    expect(ASSESSMENT_GROUP.insufficient_evidence).toBe("abstain");
    expect(ASSESSMENT_COLOR.insufficient_evidence).not.toBe(ASSESSMENT_COLOR.supported);
    expect(ASSESSMENT_COLOR.contradicted).toBe(ASSESSMENT_COLOR.likely_false_positive);
    expect(new Set(Object.values(GROUP_COLOR).map((c) => c.light)).size).toBe(3);
  });
  it("formats missing values as a dash instead of zero", () => {
    expect(pct(null)).toBe("–");
    expect(pct(0.256, 1)).toBe("25.6%");
    expect(area(250)).toBe("250 m²");
    expect(area(25_000)).toBe("2.50 ha");
    expect(area(8.74e6)).toBe("8.74 km²");
  });
});
