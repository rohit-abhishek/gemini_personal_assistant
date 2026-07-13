import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from typing import Protocol

from dotenv import load_dotenv
from google import genai
from google.genai import types
from openai import OpenAI

load_dotenv(override=True)


@dataclass
class QuestionCard:
    prompt: str
    expected_points: list[str]
    brief_answer: str
    references: list[tuple[str, str]]


@dataclass
class CoachDecision:
    status: str
    coach_reply: str


class LLMProvider(Protocol):
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        ...


class GeminiProvider:
    def __init__(self, model: str) -> None:
        self.model = model
        self.client = genai.Client()

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.2,
            ),
        )
        return (response.text or "").strip()


class OpenAIProvider:
    def __init__(self, model: str) -> None:
        self.model = model
        self.client = OpenAI()

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        completion = self.client.chat.completions.create(
            model=self.model,
            temperature=0.2,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return (completion.choices[0].message.content or "").strip()


AWS_SAA_QUESTIONS: list[QuestionCard] = [
    QuestionCard(
        prompt=(
            "A company runs a stateless web application on EC2 Auto Scaling behind an ALB. "
            "User-uploaded files must be shared across instances. What is the best storage choice?"
        ),
        expected_points=[
            "Use Amazon S3 for shared durable object storage",
            "Avoid local instance storage for shared uploads",
            "Optional: use pre-signed URLs or app integration with S3",
        ],
        brief_answer=(
            "Use Amazon S3 to store uploads. It is durable, shared across all instances, and "
            "decouples storage from compute."
        ),
        references=[
            ("Amazon S3 user guide", "https://docs.aws.amazon.com/AmazonS3/latest/userguide/Welcome.html"),
            ("Well-Architected reliability", "https://docs.aws.amazon.com/wellarchitected/latest/reliability-pillar/welcome.html"),
        ],
    ),
    QuestionCard(
        prompt=(
            "Your application uses Amazon RDS for MySQL and needs disaster recovery in another region "
            "with low RPO and automated replication. Which feature should you choose?"
        ),
        expected_points=[
            "Use cross-Region read replica for RDS MySQL",
            "Asynchronous replication across regions",
            "Promote replica during disaster recovery",
        ],
        brief_answer=(
            "Use an Amazon RDS cross-Region read replica, then promote it in the DR region if a failover is required."
        ),
        references=[
            ("RDS read replicas", "https://docs.aws.amazon.com/AmazonRDS/latest/UserGuide/USER_ReadRepl.html"),
            ("Disaster recovery options in AWS", "https://docs.aws.amazon.com/whitepapers/latest/disaster-recovery-workloads-on-aws/disaster-recovery-options-in-the-cloud.html"),
        ],
    ),
    QuestionCard(
        prompt=(
            "A queue-based worker system must process messages exactly once whenever possible and avoid "
            "duplicate processing. Which SQS queue type is most suitable and why?"
        ),
        expected_points=[
            "Use SQS FIFO queue",
            "FIFO supports message deduplication and ordering",
            "Throughput tradeoff compared to Standard queue",
        ],
        brief_answer=(
            "Use Amazon SQS FIFO. It supports deduplication and ordered processing, helping enforce near exactly-once handling."
        ),
        references=[
            ("SQS FIFO queues", "https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/FIFO-queues.html"),
            ("SQS best practices", "https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/sqs-best-practices.html"),
        ],
    ),
    QuestionCard(
        prompt=(
            "An application stores session state in ElastiCache Redis. You need higher availability with "
            "automatic failover. What architecture setting is required?"
        ),
        expected_points=[
            "Use Redis replication group with Multi-AZ",
            "Enable automatic failover",
            "Primary-replica design for resilience",
        ],
        brief_answer=(
            "Configure ElastiCache for Redis with a replication group, Multi-AZ, and automatic failover enabled."
        ),
        references=[
            ("ElastiCache high availability", "https://docs.aws.amazon.com/AmazonElastiCache/latest/dg/AutoFailover.html"),
            ("Redis replication groups", "https://docs.aws.amazon.com/AmazonElastiCache/latest/dg/Replication.html"),
        ],
    ),
    QuestionCard(
        prompt=(
            "A solution must allow private access from VPC resources to Amazon S3 without using an internet gateway or NAT. "
            "What should you implement?"
        ),
        expected_points=[
            "Use a VPC endpoint for S3",
            "Gateway endpoint is the common choice for S3",
            "Traffic stays on AWS network without NAT/IGW",
        ],
        brief_answer=(
            "Create a VPC endpoint for Amazon S3 (typically a Gateway endpoint) so private subnets reach S3 without NAT or IGW."
        ),
        references=[
            ("VPC endpoints", "https://docs.aws.amazon.com/vpc/latest/privatelink/vpc-endpoints.html"),
            ("Gateway endpoints", "https://docs.aws.amazon.com/vpc/latest/privatelink/gateway-endpoints.html"),
        ],
    ),
]


EXIT_WORDS = {"exit", "quit", "q"}
IDK_PATTERNS = [
    r"^i\s*don'?t\s*know\.?$",
    r"^dont\s*know\.?$",
    r"^idk\.?$",
    r"^not\s*sure\.?$",
]

COACH_SYSTEM_PROMPT = """You are an AWS Solutions Architect Associate coach.

Rules:
1. Ask for or reward rationale (the student's why), not only the final option.
2. Never reveal the full final answer unless the student explicitly says they don't know.
3. For partially correct answers, guide with a hint and a small next step.
4. Keep tone motivating, concise, and constructive.
5. If student asks a clarification question, answer it briefly and then return focus to the same question.
6. Decide CORRECT only if the student's response is technically right and includes rationale.

Return STRICT JSON only:
{
  "status": "correct" | "needs_rationale" | "try_again" | "clarify",
  "coach_reply": "your short coaching message"
}
"""


def is_idk(message: str) -> bool:
    lowered = message.strip().lower()
    return any(re.match(pattern, lowered) for pattern in IDK_PATTERNS)


def format_references(references: list[tuple[str, str]]) -> str:
    lines = ["References to explore:"]
    for title, url in references:
        lines.append(f"- {title}: {url}")
    return "\n".join(lines)


def parse_decision(raw_text: str) -> CoachDecision:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()

    try:
        obj = json.loads(cleaned)
        status = obj.get("status", "try_again")
        coach_reply = obj.get("coach_reply", "Nice attempt. Can you explain your reasoning in one or two lines?")
    except json.JSONDecodeError:
        status = "try_again"
        coach_reply = "Nice attempt. Can you explain your reasoning in one or two lines?"

    if status not in {"correct", "needs_rationale", "try_again", "clarify"}:
        status = "try_again"
    return CoachDecision(status=status, coach_reply=coach_reply)


def build_provider(provider_name: str | None = None, model_name: str | None = None) -> LLMProvider:
    provider = (provider_name or os.getenv("LLM_PROVIDER", "gemini")).strip().lower()
    if provider == "openai":
        if "OPENAI_API_KEY" not in os.environ:
            print("Error: OPENAI_API_KEY is not set.")
            sys.exit(1)
        model = model_name or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
        return OpenAIProvider(model=model)

    if "GEMINI_API_KEY" not in os.environ:
        print("Error: GEMINI_API_KEY is not set.")
        sys.exit(1)
    model = model_name or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    return GeminiProvider(model=model)


def evaluate_attempt(llm: LLMProvider, card: QuestionCard, student_input: str) -> CoachDecision:
    user_prompt = f"""
Current question:
{card.prompt}

Expected points:
{json.dumps(card.expected_points, ensure_ascii=True)}

Student response:
{student_input}

Return JSON only.
"""
    raw = llm.generate(COACH_SYSTEM_PROMPT, user_prompt)
    return parse_decision(raw)


def print_question(index: int, total: int, card: QuestionCard) -> None:
    print(f"\nQuestion {index + 1}/{total}")
    print(card.prompt)
    print("Share your answer and your rationale (why).")


def run_coaching_session(llm: LLMProvider) -> None:
    print("AWS SAA Coach is ready.")
    print("Type 'exit' anytime to stop.\n")

    total = len(AWS_SAA_QUESTIONS)
    for i, card in enumerate(AWS_SAA_QUESTIONS):
        print_question(i, total, card)

        while True:
            student_input = input("you ❯ ").strip()
            if not student_input:
                continue
            if student_input.lower() in EXIT_WORDS:
                print("Session ended. Keep going, you are building strong exam instincts.")
                return

            if is_idk(student_input):
                print("\nCoach:")
                print(card.brief_answer)
                print("You can do this. Read the references and try explaining this back in your own words.")
                print(format_references(card.references))
                break

            decision = evaluate_attempt(llm, card, student_input)
            print("\nCoach:")
            print(decision.coach_reply)
            print(format_references(card.references))

            if decision.status == "correct":
                print("Great work. Let us move to the next one.")
                break
            if decision.status == "needs_rationale":
                print("You are close. Add your reasoning to lock this in.")
            elif decision.status == "clarify":
                print("Now take another shot at the same question.")
            else:
                print("Keep going. You are one step away.")

    print("\nAwesome effort. You completed the current coaching set.")


def main() -> None:
    parser = argparse.ArgumentParser(description="AWS SAA coaching assistant")
    parser.add_argument(
        "--provider",
        choices=["gemini", "openai"],
        default=os.getenv("LLM_PROVIDER", "gemini"),
        help="LLM provider to use (default: env LLM_PROVIDER or gemini).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override model name for selected provider.",
    )
    args = parser.parse_args()

    llm = build_provider(provider_name=args.provider, model_name=args.model)
    run_coaching_session(llm)


if __name__ == "__main__":
    main()
