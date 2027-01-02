/** One of several options. Describe the options ({ option: description }, or "" for none), or give a plain list. */
export interface ChoiceQuestion {
  type: "choice";
  instructions: string;
  criteria: Record<string, string> | readonly string[];
}
/** Yes or no. criteria, if given, say what each answer means. */
export interface NoulQuestion {
  type: "noul";
  instructions: string;
  criteria?: { false: string; true: string };
}
/** A level on a scale, lowest first. */
export interface ScoreQuestion {
  type: "score";
  instructions: string;
  criteria: readonly string[];
}
export type Question = ChoiceQuestion | NoulQuestion | ScoreQuestion;
export type Questions = Record<string, Question>;

interface Common {
  /** The probability of the answer given. */
  confidence: number;
  /** Only with minConfidence: the confidence is below it. */
  abstain?: boolean;
}
export interface ChoiceAnswer extends Common {
  type: "choice";
  choice: string;
  probabilities: Record<string, number>;
}
export interface NoulAnswer extends Common {
  type: "noul";
  /** The probability of yes. */
  noul: number;
  answer: boolean;
}
export interface ScoreAnswer extends Common {
  type: "score";
  /** The most likely level, counted from 0. */
  level: number;
  /** The average level, weighted by probability. */
  score: number;
  legend: Record<string, string>;
  probabilities: Record<string, number>;
}
export type Answer<Q extends Question = Question> = Q extends { type: "choice" } ? ChoiceAnswer : Q extends { type: "noul" } ? NoulAnswer : ScoreAnswer;

export interface Result<Q extends Questions = Questions> {
  model: string;
  answers: { [K in keyof Q]: Answer<Q[K]> };
  usage: {
    state_tokens: number;
    /** Tokens cut off at the end, because the text was too long. */
    state_tokens_dropped: number;
    truncated: boolean;
    /** There was nothing to read: every option has the same probability. */
    empty?: true;
    /** Each question read the text on its own. */
    separate?: true;
  };
}

export interface PredictOptions {
  /**
   * Let each question read the text on its own. In one pass the questions of a call influence each other a little.
   * Takes about twice as long for short texts and five questions, more for long texts. Default: false.
   */
  separate?: boolean;
  /** Mark answers below this confidence with abstain: true. */
  minConfidence?: number;
}

/** A text, or JSON data whose field names the questions can refer to. */
export type Text = string | object;

export class Judith {
  private constructor();
  readonly name: string;
  /** Answer questions about one text. */
  predict<const Q extends Questions>(text: Text, questions: Q, options?: PredictOptions): Promise<Result<Q>>;
  /** The same questions for many texts, one after the other; one result per text, in order. */
  predictBatch<const Q extends Questions>(texts: readonly Text[], questions: Q, options?: PredictOptions): Promise<Result<Q>[]>;
  /** Free the model's memory. */
  close(): Promise<void>;
}

export interface LoadOptions {
  /** Where downloaded models are kept. Default: the variable JUDITH_CACHE, or .cache/judith in your home folder. */
  cacheDir?: string;
  /** A branch, tag or commit of the model on Hugging Face. Default: "main". */
  revision?: string;
  /** Called while the model downloads, with bytes. */
  onProgress?: (progress: { loaded: number; total: number }) => void;
  /** Processor threads. Default: chosen by ONNX Runtime. */
  threads?: number;
  /** Passed on to onnxruntime-node's InferenceSession.create. */
  sessionOptions?: object;
}

/**
 * Load a lite model: a Hugging Face model id (downloaded once, then kept) or a local folder.
 * "arxhr007/judith-v2-lite" (default) is for English, "arxhr007/judith-ml-v2-lite" for other languages.
 */
export function load(model?: string, options?: LoadOptions): Promise<Judith>;

/** A copy of a set of ready-made questions. */
export function questions(name: "email" | "support" | "moderation" | "guard" | "model_choice"): Questions;
