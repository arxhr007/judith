import { BaseDecisionModel, type ClassifierResponse, type Question, type State } from "@langchain/core/decisions";
import type { Judith, LoadOptions } from "./index.js";

/** Tested wordings for modelRouterMiddleware: say what the tasks are like, not what the models are like. */
export const ROUTE: string;
export const EASY: string;
export const HARD: string;
/** For autoModeMiddleware. A second net only: in our test it stopped half of the risky calls. */
export const TOOL_RISK: { instructions: string; criteria: { true: string; false: string } };

export interface JudithClassifierOptions extends LoadOptions {
  /** A lite model: Hugging Face id or folder. Default: "arxhr007/judith-v2-lite". Loaded on the first question. */
  model?: string;
  /** Let each question read the text on its own. */
  separate?: boolean;
  /** A model you have already loaded, used instead. */
  judith?: Judith;
}

/** Judith as a LangChain decision model. Confidence is the probability of the answer given. */
export class JudithClassifier extends BaseDecisionModel {
  constructor(options?: JudithClassifierOptions);
  lc_namespace: string[];
  separate?: boolean;
  get _provider(): string;
  _classify(state: State, questions: Record<string, Question>): Promise<ClassifierResponse>;
}
