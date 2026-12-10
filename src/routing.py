"""[PDF GUIDELINE 4] Routing and escalation policy -- the "hybrid" design.

PDF GUIDELINE 4: "Route complaint/negative-sentiment messages distinctly -- e.g.
prepend an apology/acknowledgment before the RAG-generated answer, or flag for
human escalation instead of auto-responding, depending on your design choice
(document whichever you pick and why)."

This module IS that documentation -- see WHY HYBRID below.

It also supplies the two [PDF MODULE 3] routing buckets that the Bitext dataset
has no labels for:

    "greeting / goodbye / gratitude (small talk, no retrieval needed)"
        -> detect_small_talk()
    "out_of_scope"
        -> the retrieval-score floor in apply_retrieval_outcome()
           (NOT the intent-confidence threshold -- see the comment on
           MIN_INTENT_CONFIDENCE below for the measurement that ruled that
           intuitive design out)

WHY HYBRID (this is the documented design choice the task asks for):

Three obvious policies exist for an angry or complaining customer:

  1. Tone-only  -- change the wording, route identically. Cheap, but it ignores
     the task's requirement that complaints get priority handling, and an angry
     customer gets no path to a human.
  2. Hard escalation -- complaint or negative sentiment bypasses RAG and returns
     "a human will contact you". Safe, but it is a dead end: a customer who
     angrily asks "WHERE IS MY REFUND" gets no answer to a question the
     knowledge base can answer perfectly well.
  3. Hybrid (chosen) -- always try to answer, and escalate *in addition*.

Under the hybrid policy every answerable message gets a grounded RAG answer.
Sentiment changes the *tone* (a negative message gets an explicit apology
prefixed before the answer), and intent/retrieval-confidence independently
raise an ``escalate`` flag plus a priority level that a real ticketing system
would act on. The customer is never left empty-handed, and the business still
gets its priority queue. The one case where we do *not* generate an answer is
when retrieval fails (see ``MIN_RETRIEVAL_SCORE``): there, guessing is worse
than honestly admitting the gap and offering a human -- which is exactly what
the task's suggested prompt asks for.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from src.config import (
    INTENT_TO_ROUTE,
    MIN_RETRIEVAL_SCORE,
    OUT_OF_SCOPE_ROUTE,
    SMALL_TALK_ROUTE,
)

Priority = Literal["low", "normal", "high", "urgent"]

# ---------------------------------------------------------------------------
# Why the intent-confidence floor is set so low
# ---------------------------------------------------------------------------
# The intuitive design makes this threshold the `out_of_scope` gate. Measured,
# that does not work, and it actively causes harm. Two findings:
#
#   1. It cannot separate in-scope from out-of-scope (notebook 3, section 8b):
#        out-of-scope confidence  0.268 - 0.962
#        in-scope confidence      0.780 - 0.996   <- overlapping
#      "is the stock market open today" scores 0.962, higher than the genuine
#      "i want a refund" at 0.780.
#
#   2. At 0.30 it produced a FALSE REFUSAL in end-to-end testing. A Spanish
#      customer's "Where is my order? I've been waiting three weeks and I'm
#      very upset" was correctly classified `track_order` -- but at only 0.268
#      confidence, because Bitext's templated training questions are short and
#      single-clause while this one is verbose and compound. The gate refused a
#      question the knowledge base answers perfectly well.
#
# The 27-way probability spreads out on any message longer or messier than the
# training templates, which is exactly what real customers write. So this floor
# is demoted to what it can actually do -- catch degenerate input (empty after
# cleaning, or a single stray character) -- and the real out-of-scope gate is
# the retrieval score in `apply_retrieval_outcome`, which separates the same
# query sets perfectly (out-of-scope 0.163-0.426 vs in-scope 0.880-0.974).
MIN_INTENT_CONFIDENCE = 0.05

# ---------------------------------------------------------------------------
# Small talk
# ---------------------------------------------------------------------------
# The Bitext dataset contains no greetings, goodbyes or thank-yous, so the
# supervised intent classifier cannot possibly predict them -- it would force
# "hi" into the nearest support intent. The task lists small talk as a routing
# category that "needs no retrieval", so we detect it with a deliberately
# narrow keyword rule that runs *before* the classifier. The rule only fires on
# very short messages, so "hi, my order never arrived" is still classified
# normally rather than being answered with a greeting.

GREETING_WORDS = {
    "hi", "hello", "hey", "heya", "hiya", "yo", "greetings",
    "good morning", "good afternoon", "good evening", "good day",
}
GOODBYE_WORDS = {
    "bye", "goodbye", "good bye", "see you", "see ya", "farewell",
    "cya", "have a good day", "have a nice day",
}
GRATITUDE_WORDS = {
    "thanks", "thank you", "thankyou", "thx", "ty", "cheers",
    "much appreciated", "appreciate it", "thanks a lot", "many thanks",
    "thank you so much", "thanks so much",
}

SMALL_TALK_MAX_WORDS = 5

SMALL_TALK_REPLIES = {
    "greeting": (
        "Hello! Thanks for getting in touch with our support team. "
        "How can I help you today?"
    ),
    "goodbye": (
        "Thanks for contacting us. If anything else comes up, we are here "
        "any time. Have a great day!"
    ),
    "gratitude": (
        "You're very welcome! Is there anything else I can help you with?"
    ),
}


def detect_small_talk(text: str) -> str | None:
    """Return "greeting" / "goodbye" / "gratitude", or None.

    Only fires on short messages so that a greeting attached to a real question
    ("hi, where is my order?") falls through to the intent classifier.
    """
    if not text:
        return None
    cleaned = text.lower()
    for punctuation in "!.,?":
        cleaned = cleaned.replace(punctuation, " ")
    normalized = " ".join(cleaned.split())
    if not normalized or len(normalized.split()) > SMALL_TALK_MAX_WORDS:
        return None

    for bucket, vocabulary in (
        ("gratitude", GRATITUDE_WORDS),
        ("goodbye", GOODBYE_WORDS),
        ("greeting", GREETING_WORDS),
    ):
        for phrase in vocabulary:
            # Exact match, or the phrase plus a short filler ("hi there").
            if normalized == phrase or normalized.startswith(phrase + " "):
                return bucket
    return None


# ---------------------------------------------------------------------------
# Empathy prefixes
# ---------------------------------------------------------------------------
# Prepended deterministically rather than left to the LLM, so the apology is
# guaranteed to be present for a negative-sentiment customer even if the model
# ignores that part of the system prompt.

EMPATHY_PREFIX = {
    ("negative", True): (
        "I'm really sorry about this experience, and I completely understand "
        "your frustration. I've flagged your case for priority review by our "
        "support team, and here is what I can tell you right now:"
    ),
    ("negative", False): (
        "I'm sorry you're dealing with this, and I understand how frustrating "
        "it must be. Let me help you straight away:"
    ),
    ("neutral", True): (
        "Thank you for raising this with us. I've passed your feedback on to "
        "our support team, and here is the information you asked for:"
    ),
    ("positive", True): (
        "Thank you so much for taking the time to share this feedback -- I've "
        "forwarded it to our team. To answer your question:"
    ),
}

ESCALATION_NOTE = (
    "\n\nBecause this needs a closer look, I've also escalated your case to a "
    "human support agent, who will follow up with you directly."
)

NO_CONTEXT_ANSWER = (
    "I'm sorry -- I couldn't find anything in our support knowledge base that "
    "reliably answers this, and I don't want to guess about something that "
    "affects your order or account. I'm connecting you with a human support "
    "agent who can look into it properly."
)

OUT_OF_SCOPE_ANSWER = (
    "I'm sorry, but that falls outside what I can help with here -- I'm the "
    "support assistant for orders, deliveries, refunds, invoices and account "
    "questions. If you'd like, I can connect you with a human agent, or you "
    "can ask me anything about your orders or account."
)


# ---------------------------------------------------------------------------
# Decision object
# ---------------------------------------------------------------------------

@dataclass
class RoutingDecision:
    """The outcome of the routing stage, before generation."""

    route: str
    needs_retrieval: bool
    escalate: bool
    priority: Priority
    empathy_prefix: str = ""
    canned_answer: str | None = None
    reasons: list[str] = field(default_factory=list)


def route_to_bucket(fine_intent: str) -> str:
    """Map one of the 27 gold Bitext intents to its 7-bucket routing category."""
    return INTENT_TO_ROUTE.get(fine_intent, OUT_OF_SCOPE_ROUTE)


def decide(
    *,
    fine_intent: str | None,
    route: str,
    tone: str,
    intent_confidence: float,
    small_talk: str | None = None,
    min_intent_confidence: float = MIN_INTENT_CONFIDENCE,
) -> RoutingDecision:
    """Decide the response path for a message, before retrieval.

    Args:
        fine_intent: predicted 27-class intent, or None for small talk.
        route: the 7-class routing bucket.
        tone: "negative" | "neutral" | "positive".
        intent_confidence: classifier confidence in ``fine_intent``.
        small_talk: "greeting"/"goodbye"/"gratitude" if the rule fired.
        min_intent_confidence: a floor for degenerate input only -- see
            ``MIN_INTENT_CONFIDENCE``. It is deliberately *not* the
            out-of-scope gate; ``apply_retrieval_outcome`` is.
    """
    reasons: list[str] = []

    # --- Small talk: answered from a template, no retrieval, no LLM call. ---
    if small_talk is not None:
        reasons.append(f"small-talk rule matched ({small_talk}); no retrieval needed")
        return RoutingDecision(
            route=SMALL_TALK_ROUTE,
            needs_retrieval=False,
            escalate=False,
            priority="low",
            canned_answer=SMALL_TALK_REPLIES[small_talk],
            reasons=reasons,
        )

    # --- Degenerate input: the classifier has essentially no signal at all.
    #     This is NOT the out-of-scope gate -- see MIN_INTENT_CONFIDENCE above.
    if intent_confidence < min_intent_confidence:
        reasons.append(
            f"intent confidence {intent_confidence:.3f} < {min_intent_confidence:.3f}; "
            "no usable signal in the message"
        )
        return RoutingDecision(
            route=OUT_OF_SCOPE_ROUTE,
            needs_retrieval=False,
            escalate=True,
            priority="normal",
            canned_answer=OUT_OF_SCOPE_ANSWER,
            reasons=reasons,
        )

    # --- Everything else goes through RAG. Sentiment and intent then decide
    #     tone and priority independently of each other. ---
    is_complaint = route == "complaint"
    escalate = False
    priority: Priority = "normal"

    if is_complaint:
        escalate = True
        priority = "high"
        reasons.append("complaint/review intent -> flagged for priority handling")

    if tone == "negative":
        reasons.append("negative sentiment -> apologetic tone")
        if is_complaint:
            priority = "urgent"
            reasons.append("complaint + negative sentiment -> urgent escalation")
        else:
            priority = "high"
    elif tone == "positive" and not is_complaint:
        priority = "low"

    prefix = EMPATHY_PREFIX.get((tone, is_complaint), "")

    return RoutingDecision(
        route=route,
        needs_retrieval=True,
        escalate=escalate,
        priority=priority,
        empathy_prefix=prefix,
        reasons=reasons,
    )


def apply_retrieval_outcome(
    decision: RoutingDecision, top_score: float | None
) -> RoutingDecision:
    """Downgrade to an honest "I don't know" when retrieval is too weak.

    Called after retrieval. If the best-matching KB entry is below
    ``MIN_RETRIEVAL_SCORE`` the grounding context does not actually cover the
    question, so we refuse to generate and escalate instead -- guessing about
    someone's refund is the one failure mode worth hard-coding against.
    """
    if not decision.needs_retrieval:
        return decision

    if top_score is None or top_score < MIN_RETRIEVAL_SCORE:
        shown = "none" if top_score is None else format(top_score, ".2f")
        decision.reasons.append(
            f"top retrieval score {shown} < {MIN_RETRIEVAL_SCORE}; "
            "knowledge base does not cover this"
        )
        decision.needs_retrieval = False
        decision.canned_answer = NO_CONTEXT_ANSWER
        decision.escalate = True
        # Report the bucket the deciding signal implies. This is what makes
        # `out_of_scope` a real routing outcome: it is set by the retrieval
        # floor, which can measure "nothing in the KB is like this", rather
        # than by a classifier that has no such class to predict.
        decision.route = OUT_OF_SCOPE_ROUTE
        if decision.priority in ("low", "normal"):
            decision.priority = "high"
    return decision
