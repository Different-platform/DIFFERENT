import { formatYears } from "@/lib/differ/years";
import type { CandidateGroup } from "@/lib/differ/types";

/**
 * The shortlist: variables the judge considered, so a researcher can compare
 * them and choose. Shown when no variable matches exactly (RELATED), or when
 * several fit (MEASURED). The judge's pick is marked; the others are
 * candidates, not answers.
 */
export function CandidateList({
  groups,
  showConcept,
}: {
  groups: CandidateGroup[];
  showConcept: boolean;
}) {
  return (
    <div className="flex flex-col gap-2">
      {groups.map((group) => (
        <section
          key={group.concept}
          className="rounded-md border border-dashed border-border bg-card/50 px-3 py-2"
          aria-label={`Candidate variables for ${group.concept}`}
        >
          <p className="mb-1.5 text-xs font-medium text-muted-foreground">
            {showConcept && <span className="text-foreground">{group.concept}: </span>}
            {group.verdict === "RELATED"
              ? `${showConcept ? "n" : "N"}o exact match. Closest variables to compare`
              : `${showConcept ? "s" : "S"}everal variables fit. Compare before choosing`}
          </p>
          <ul className="flex flex-col divide-y divide-border">
            {group.candidates.map((candidate) => (
              <li key={candidate.variable_name} className="py-1.5 text-xs">
                <div className="flex flex-wrap items-baseline gap-x-2 gap-y-0.5">
                  <span className="font-mono text-sm font-semibold text-primary">
                    {candidate.variable_name}
                  </span>
                  {candidate.chosen && (
                    <span className="rounded bg-primary/10 px-1.5 text-[11px] font-medium text-primary">
                      {group.verdict === "RELATED" ? "closest match" : "fits"}
                    </span>
                  )}
                  <span className="text-muted-foreground">{candidate.section}</span>
                  <span className="text-muted-foreground">·</span>
                  <span className="text-muted-foreground">p. {candidate.page}</span>
                  {candidate.years && candidate.years.length > 0 && (
                    <>
                      <span className="text-muted-foreground">·</span>
                      <span className="text-muted-foreground">
                        asked {formatYears(candidate.years)}
                      </span>
                    </>
                  )}
                </div>
                {candidate.description && (
                  <p className="mt-0.5 text-foreground">{candidate.description}</p>
                )}
                {candidate.question_text && (
                  <p className="mt-0.5 line-clamp-2 font-mono text-muted-foreground">
                    {candidate.question_text}
                  </p>
                )}
              </li>
            ))}
          </ul>
        </section>
      ))}
    </div>
  );
}
