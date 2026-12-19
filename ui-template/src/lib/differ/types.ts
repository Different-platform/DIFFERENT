export type Verdict = "MEASURED" | "RELATED" | "ABSENT";
export type RouteIntent = "codebook" | "data" | "both";

export interface Citation {
  variable_name: string;
  section: string;
  page: number;
  survey_year: number;
  /** UI-only mock extras for the expanded card */
  description?: string;
  question_text?: string;
  /** Every survey year the variable was asked in. Absent on older messages. */
  years?: number[] | null;
}

/** One variable in a shortlist, with what a researcher needs to choose. */
export interface Candidate {
  variable_name: string;
  description?: string | null;
  question_text?: string | null;
  section: string;
  page: number;
  survey_year: number;
  years?: number[] | null;
  /** The judge picked this one (it is also the citation). */
  chosen: boolean;
}

/** Candidates for one concept: the question, or one part of it. */
export interface CandidateGroup {
  concept: string;
  verdict: Verdict;
  candidates: Candidate[];
}

export interface SqlResult {
  sql: string;
  verified: boolean;
  problems: string[];
}

export interface NumericResult {
  columns: string[];
  rows: (string | number)[][];
  weight_variable: string;
}

export interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations?: Citation[];
  /** Shortlist shown when the app is unsure or several variables fit. */
  candidates?: CandidateGroup[];
  verdict?: Verdict;
  sql?: SqlResult;
  /** Every query of a multi-year answer, one per survey year, in order. */
  sqls?: SqlResult[];
  result?: NumericResult;
  /** UI-only streaming state */
  route?: RouteIntent;
  phase?: "routing" | "streaming" | "done";
}

export interface Conversation {
  id: string;
  title: string;
  default_year: number | null;
  created_at: string;
  messages: Message[];
  /**
   * False for a conversation loaded from GET /api/conversations, whose
   * messages have not been fetched yet — the sidebar lists history by
   * title alone, so the full thread is only fetched once the researcher
   * actually clicks into it. True for a conversation with nothing to
   * lazy-load (a blank new one, or a mock demo thread).
   */
  historyLoaded?: boolean;
}

// Only years whose data is loaded in the backend. 2017-2018 are in the spec
// but were never ingested (no value-label codebooks were available), so
// offering them would only produce answers that say "nothing found".
export const SURVEY_YEARS = [2019, 2020, 2021, 2022, 2023] as const;
