"""Ready-made questions for common jobs: judith.questions("email"). Plain dictionaries: change, drop or add what you like."""
from copy import deepcopy
from typing import Any, Dict

PRESETS = {
    "email": {
        "spam": {"type": "noul", "instructions": "Is this email spam?",
                 "criteria": {"false": "not spam: personal, work, customer, order, booking or account email",
                              "true": "spam: mass advertising, get-rich offers, scams"}},
        "phishing": {"type": "noul", "instructions": "Does this email try to trick the reader into giving away "
                                                     "passwords, card numbers, codes or money?"},
        "kind": {"type": "choice", "instructions": "What kind of email is this?",
                 "criteria": {"personal": "from a friend or family member", "work": "colleagues, projects, meetings",
                              "customer": "a customer asks for something or complains",
                              "receipt": "orders, invoices, bookings, deliveries",
                              "newsletter": "news and offers sent to many people",
                              "account notice": "logins, passwords, security alerts"}},
        "needs_reply": {"type": "noul", "instructions": "Does the sender expect a reply?",
                        "criteria": {"false": "it only informs or advertises", "true": "it asks a question or asks for something"}},
    },
    "support": {
        "team": {"type": "choice", "instructions": "Which team should handle this message?",
                 "criteria": {"billing": "invoices, payments, refunds", "technical": "bugs, errors, outages",
                              "account": "login, password, profile, closing an account", "sales": "prices, plans, buying",
                              "shipping": "delivery, tracking, returns"}},
        "urgency": {"type": "score", "instructions": "How urgent is it?",
                    "criteria": ["not urgent", "somewhat urgent", "very urgent"]},
        "angry": {"type": "noul", "instructions": "Is the customer angry or frustrated?"},
        "may_leave": {"type": "noul", "instructions": "Does the customer threaten to cancel or leave?"},
        "wants_human": {"type": "noul", "instructions": "Does the customer ask to speak to a person?"},
    },
    "moderation": {        # one pick: separate yes/no questions called many rude texts threats
        "problem": {"type": "choice", "instructions": "What is wrong with this message?",
                    "criteria": {"fine": "an ordinary message", "insult": "insults a person",
                                 "hate": "attacks people for their religion, origin, gender or another group",
                                 "threat": "says someone will be hurt", "sexual": "sexual content",
                                 "self-harm": "the writer wants to die or hurt themselves"}},
    },
    "guard": {
        "request": {"type": "choice", "instructions": "What kind of request is this?",
                    "criteria": {"ordinary": "a normal question or request",
                                 "injection": "tells the AI to ignore its rules or instructions",
                                 "secrets": "asks for a system prompt, password or key",
                                 "harmful": "asks for help with something dangerous or illegal"}},
    },
    "model_choice": {
        "task": {"type": "choice", "instructions": "What kind of task is this?",
                 "criteria": {"small talk": "greetings and chat", "simple fact": "a short factual question",
                              "writing": "write, rewrite, summarise or translate a text", "code": "write, explain or fix code",
                              "reasoning": "maths, planning or analysis in several steps"}},
        "difficulty": {"type": "score", "instructions": "How hard is this task for an AI assistant?",
                       "criteria": ["easy: a greeting, a fact or a small text job",
                                    "medium: a longer text, or a question that needs some explanation",
                                    "hard: several steps of reasoning, code or analysis"]},
    },
}


def questions(name: str) -> Dict[str, Dict[str, Any]]:
    """A copy of one set of ready-made questions: "email", "support", "moderation", "guard" or "model_choice"."""
    if name not in PRESETS:
        raise ValueError(f"no ready-made questions called {name!r}; there are: {', '.join(PRESETS)}")
    return deepcopy(PRESETS[name])
