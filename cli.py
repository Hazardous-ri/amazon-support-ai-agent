"""
Interactive Command Line Interface (CLI) for Amazon Customer Support AI Agent.

Allows live testing of custom tweets, inspecting PII masking, intent classification,
historical RAG retrieval, risk-weighted triage decisions, and grounded draft replies.
"""

import os
import sys
import json
from rich.panel import Panel
from rich.prompt import Prompt
from tabulate import tabulate

from src.agent.support_agent import ProductionAmazonSupportAgent
from src.utils.logger import console, log_info, log_step, log_success, log_warning

PRESET_TEST_TWEETS = [
    {
        "title": "High-Value OLED TV Damage ($1200)",
        "tweet": "@AmazonHelp My new $1200 OLED TV arrived with a punctured box and shattered panel. Driver refused to take it back. Order #114-8291048-4920194. I want a replacement NOW!"
    },
    {
        "title": "Account Compromise / Hacking Alert",
        "tweet": "URGENT @AmazonHelp! I received 3 password reset emails and an order confirmation for an iPad I never bought! Someone hacked my account user@email.com!"
    },
    {
        "title": "Standard Tracking Delay within 24h Buffer",
        "tweet": "@AmazonHelp My order #112-9482019-3829102 was supposed to arrive by 8 PM yesterday. Tracking hasn't updated since Tuesday. Where is my package?"
    },
    {
        "title": "Electrical Safety Hazard / Smoking Blender",
        "tweet": "@AmazonHelp The blender I bought 2 weeks ago started smoking and sparking when I plugged it in! Order #113-4928103-9201948."
    },
    {
        "title": "Routine Whole Foods Drop-off Return Policy",
        "tweet": "How long does Amazon gift card refund take after dropping off at Whole Foods dropoff point? @AmazonHelp"
    }
]

def format_output(result: dict):
    console.print("\n" + "="*80, style="bold blue")
    console.print(f"[bold cyan]AI CUSTOMER SUPPORT AGENT — TELEMETRY & AUDIT TRAIL[/bold cyan]")
    console.print("="*80 + "\n", style="bold blue")

    # 1. Input & Preprocessing
    console.print(Panel(
        f"[bold white]Raw Input:[/bold white] {result['input_tweet']}\n\n"
        f"[bold white]Cleaned Text:[/bold white] {result['cleaned_text']}\n\n"
        f"[bold white]Detected PII:[/bold white] {json.dumps(result['detected_pii'], indent=2) if result['detected_pii'] else 'None detected'}",
        title="[bold green]1. Preprocessing & Security Guardrails[/bold green]",
        border_style="green"
    ))

    # 2. Intent & Triage
    triage_color = "red" if result["triage_decision"] == "escalate_to_human" else "green"
    console.print(Panel(
        f"[bold white]Predicted Intent:[/bold white] [magenta]{result['predicted_intent']}[/magenta] (Confidence: {result['intent_confidence']*100:.1f}%)\n"
        f"[bold white]Triage Decision:[/bold white] [{triage_color}]{result['triage_decision'].upper()}[/{triage_color}]\n"
        f"[bold white]Risk Score:[/bold white] {result.get('risk_score', 0.0):.2f} / 1.00\n"
        f"[bold white]Risk Factors:[/bold white] {result.get('risk_factors', [])}\n"
        f"[bold white]Stated Reason:[/bold white] [italic]{result['triage_reason']}[/italic]",
        title="[bold yellow]2. Intent Classification & Safety Triage[/bold yellow]",
        border_style="yellow"
    ))

    # 3. Grounded Retrieval Context
    retrieved_text = ""
    for idx, doc in enumerate(result.get("retrieved_context", []), 1):
        retrieved_text += (
            f"[bold cyan]Match #{idx} (Score: {doc.get('retrieval_relevance_score', 0.0):.3f}):[/bold cyan]\n"
            f"• Historical Query: {doc.get('customer_query_snippet', '')}\n"
            f"• Verified Brand Resolution: {doc.get('brand_resolution_reply', '')}\n\n"
        )
    if not retrieved_text:
        retrieved_text = "No historical pairs retrieved."

    console.print(Panel(
        retrieved_text.strip(),
        title="[bold cyan]3. RAG Grounding Context (Historical Resolutions Bank)[/bold cyan]",
        border_style="cyan"
    ))

    # 4. Final Generated Twitter Reply
    console.print(Panel(
        f"[bold white]{result['draft_reply']}[/bold white]",
        title="[bold magenta]4. Final Grounded Brand Draft Reply (@AmazonHelp)[/bold magenta]",
        border_style="magenta"
    ))
    console.print("="*80 + "\n", style="bold blue")


def main():
    agent = ProductionAmazonSupportAgent()

    console.print("\n[bold green]================================================================[/bold green]")
    console.print("[bold green]      AMAZON SUPPORT AI AGENT — INTERACTIVE TESTING CLI         [/bold green]")
    console.print("[bold green]================================================================[/bold green]\n")

    while True:
        console.print("\n[bold cyan]Choose an action:[/bold cyan]")
        console.print("1. Enter a custom customer tweet")
        console.print("2. Test a pre-configured edge case")
        console.print("3. Exit")

        choice = Prompt.ask("\nEnter choice (1/2/3)", choices=["1", "2", "3"], default="1")

        if choice == "1":
            user_tweet = Prompt.ask("\n[bold yellow]Enter customer tweet[/bold yellow]")
            if user_tweet.strip():
                result = agent.process_tweet(user_tweet)
                format_output(result)
        elif choice == "2":
            console.print("\n[bold cyan]Select an edge case scenario:[/bold cyan]")
            for i, scenario in enumerate(PRESET_TEST_TWEETS, 1):
                console.print(f"{i}. [bold]{scenario['title']}[/bold]")
            idx = Prompt.ask("Select (1-5)", choices=[str(i) for i in range(1, len(PRESET_TEST_TWEETS)+1)], default="1")
            scenario = PRESET_TEST_TWEETS[int(idx)-1]
            console.print(f"\n[bold yellow]Running Scenario:[/bold yellow] {scenario['title']}")
            result = agent.process_tweet(scenario["tweet"])
            format_output(result)
        elif choice == "3":
            console.print("\n[bold green]Exiting CLI. Thank you![/bold green]\n")
            break

if __name__ == "__main__":
    main()
