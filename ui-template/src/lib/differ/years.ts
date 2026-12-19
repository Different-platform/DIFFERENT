/** The survey year of the table a query reads ("survey_2021" -> 2021). */
export function surveyYearOf(sql: string): number | null {
  const match = /\bsurvey_(\d{4})\b/i.exec(sql);
  return match ? Number(match[1]) : null;
}

/** [2019, 2020, 2021, 2023] -> "2019–2021, 2023" */
export function formatYears(years: number[]): string {
  const sorted = [...new Set(years)].sort((a, b) => a - b);
  if (sorted.length === 0) return "";
  const runs: string[] = [];
  let start = sorted[0];
  let prev = sorted[0];
  for (const year of sorted.slice(1).concat(Number.NaN)) {
    if (year === prev + 1) {
      prev = year;
      continue;
    }
    runs.push(start === prev ? `${start}` : `${start}–${prev}`);
    start = year;
    prev = year;
  }
  return runs.join(", ");
}
