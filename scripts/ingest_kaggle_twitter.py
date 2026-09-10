"""
Kaggle Customer Support on Twitter (thoughtvector/customer-support-on-twitter) Ingestion Pipeline.

How the real Kaggle dataset works:
- File: twcs.csv (~3 million tweets, 788 MB uncompressed)
- Columns:
    1. tweet_id: Unique identifier for the tweet
    2. author_id: Customer ID (e.g. '115712') or Brand handle (e.g. 'AmazonHelp', 'AppleSupport', 'Delta')
    3. inbound: Boolean (True = customer to brand; False = brand to customer)
    4. created_at: Date timestamp
    5. text: Raw customer or brand tweet text
    6. response_tweet_id: ID(s) of tweets responding to this tweet
    7. in_response_to_tweet_id: ID of the parent tweet this is responding to

This script:
1. Filters conversations for a target brand (default: AmazonHelp)
2. Reconstructs multi-turn conversational threads by joining parent and child tweets
3. Masks sensitive PII (Order numbers, tracking IDs, phone, email)
4. Saves extracted customer-brand resolution pairs into data/historical_resolutions.json and data/raw_subsample.json
"""

import os
import sys
import json
import csv
import argparse
from typing import Dict, List, Any

# Ensure workspace root in path
sys.path.insert(0, os.path.abspath("."))
from src.agent.preprocessor import TweetPreprocessor
from src.utils.logger import console, log_info, log_success, log_warning, log_step

def process_kaggle_csv(csv_path: str, brand_filter: str = "AmazonHelp", max_pairs: int = 1000) -> List[Dict[str, Any]]:
    """
    Parses Kaggle twcs.csv and reconstructs inbound customer -> outbound brand resolution pairs.
    """
    preprocessor = TweetPreprocessor(brand_handle=f"@{brand_filter}")
    log_info(f"Opening Kaggle Twitter dataset from: {csv_path}")
    log_info(f"Filtering for brand: @{brand_filter} (max pairs: {max_pairs})")

    # Pass 1: Index brand responses and customer queries
    tweets_by_id = {}
    inbound_queries = []

    with open(csv_path, mode="r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t_id = row.get("tweet_id")
            author = row.get("author_id", "")
            inbound = row.get("inbound", "").lower() == "true"
            text = row.get("text", "")
            resp_id = row.get("response_tweet_id", "")
            parent_id = row.get("in_response_to_tweet_id", "")

            tweets_by_id[t_id] = {
                "author_id": author,
                "inbound": inbound,
                "text": text,
                "response_tweet_id": resp_id,
                "in_response_to_tweet_id": parent_id
            }

            if inbound and (brand_filter.lower() in text.lower() or author == brand_filter):
                inbound_queries.append(t_id)

    log_info(f"Loaded {len(tweets_by_id)} tweets. Found {len(inbound_queries)} inbound queries targeting {brand_filter}.")

    # Pass 2: Reconstruct customer -> brand pairs
    resolution_pairs = []
    for q_id in inbound_queries:
        if len(resolution_pairs) >= max_pairs:
            break

        q_data = tweets_by_id.get(q_id)
        if not q_data:
            continue

        resp_ids_raw = q_data.get("response_tweet_id", "")
        if not resp_ids_raw:
            continue

        # Can have multiple response IDs comma-separated
        for r_id in resp_ids_raw.split(","):
            r_id = r_id.strip()
            r_data = tweets_by_id.get(r_id)
            if r_data and not r_data["inbound"] and brand_filter.lower() in r_data["author_id"].lower():
                # Clean and mask PII
                prep_q = preprocessor.process(q_data["text"])
                prep_r = preprocessor.process(r_data["text"])

                pair = {
                    "doc_id": f"KAGGLE-{len(resolution_pairs)+1:05d}",
                    "raw_customer_tweet": q_data["text"],
                    "cleaned_customer_query": prep_q["cleaned_tweet"],
                    "customer_query_snippet": prep_q["cleaned_tweet"],
                    "brand_resolution_reply": prep_r["cleaned_tweet"],
                    "detected_pii": prep_q["detected_pii"],
                    "brand": brand_filter,
                    "source": "kaggle_thoughtvector_customer_support"
                }
                resolution_pairs.append(pair)
                break

    log_success(f"Successfully reconstructed {len(resolution_pairs)} verified {brand_filter} resolution pairs!")
    return resolution_pairs


def generate_sample_kaggle_data():
    """
    Creates a realistic Kaggle-schema raw subsample in data/raw_subsample.json for demonstration
    when the full 788MB twcs.csv has not been manually downloaded.
    """
    os.makedirs("data", exist_ok=True)
    sample_rows = [
        {
            "tweet_id": "1158201",
            "author_id": "115712",
            "inbound": True,
            "created_at": "Tue Oct 31 22:10:00 +0000 2017",
            "text": "@AmazonHelp my order #112-9849201-4920194 arrived 4 days late and the box is open. Where is my refund?",
            "response_tweet_id": "1158202",
            "in_response_to_tweet_id": ""
        },
        {
            "tweet_id": "1158202",
            "author_id": "AmazonHelp",
            "inbound": False,
            "created_at": "Tue Oct 31 22:15:30 +0000 2017",
            "text": "We'd like to help! You can check your refund and return status under Your Orders > Return or Replace Items.",
            "response_tweet_id": "",
            "in_response_to_tweet_id": "1158201"
        },
        {
            "tweet_id": "1158203",
            "author_id": "115713",
            "inbound": True,
            "created_at": "Tue Oct 31 22:20:00 +0000 2017",
            "text": "@AmazonHelp Prime Video gives error 7031 on my TV. How do I fix?",
            "response_tweet_id": "1158204",
            "in_response_to_tweet_id": ""
        },
        {
            "tweet_id": "1158204",
            "author_id": "AmazonHelp",
            "inbound": False,
            "created_at": "Tue Oct 31 22:24:10 +0000 2017",
            "text": "Sorry for the error! Please restart your smart TV and clear the Prime Video app cache.",
            "response_tweet_id": "",
            "in_response_to_tweet_id": "1158203"
        }
    ]
    with open("data/raw_subsample.json", "w", encoding="utf-8") as f:
        json.dump(sample_rows, f, indent=2)
    log_info("Created sample Kaggle-schema subsample in data/raw_subsample.json")


def main():
    parser = argparse.ArgumentParser(description="Ingest and mine Kaggle Customer Support on Twitter dataset")
    parser.add_argument("--csv", type=str, default="", help="Path to downloaded twcs.csv from Kaggle")
    parser.add_argument("--brand", type=str, default="AmazonHelp", help="Brand handle to filter (default: AmazonHelp)")
    parser.add_argument("--max_pairs", type=int, default=500, help="Maximum number of resolution pairs to extract")
    args = parser.parse_args()

    console.print("\n[bold cyan]=== Kaggle Customer Support on Twitter Ingestion Pipeline ===[/bold cyan]\n")
    if args.csv and os.path.exists(args.csv):
        pairs = process_kaggle_csv(args.csv, brand_filter=args.brand, max_pairs=args.max_pairs)
        out_path = "data/kaggle_extracted_resolutions.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(pairs, f, indent=2)
        log_success(f"Saved extracted pairs to {out_path}")
    else:
        log_warning("No twcs.csv path provided or file not found locally.")
        log_info("To ingest the full Kaggle dataset:")
        log_info("1. Download twcs.csv from https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter")
        log_info("2. Run: python scripts/ingest_kaggle_twitter.py --csv /path/to/twcs.csv --brand AmazonHelp")
        generate_sample_kaggle_data()

if __name__ == "__main__":
    main()
