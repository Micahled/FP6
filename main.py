import sqlite3
import os
import json
from openai import OpenAI
from collections import Counter
apikey = os.getenv("OPENAI_API_KEY")

# --- 1. OpenAI API Setup ---
# IMPORTANT: Set your OpenAI API key as an environment variable.
# On Mac/Linux: export OPENAI_API_KEY='your_key_here'
# On Windows: set OPENAI_API_KEY='your_key_here'
#
# DO NOT paste your key directly into this file.
try:
    client = OpenAI()
    api_key=os.environ.get("OPENAI_API_KEY")
    api_key = apikey
        
    if os.environ.get("OPENAI_API_KEY") is None:
        print("--- WARNING ---")
        print("OPENAI_API_KEY environment variable not set.")
        print("Please set it to run the analysis.")
        print("---------------")
except Exception as e:
    print(f"Error initializing OpenAI client: {e}")
    client = None

# --- 2. Database Function ---
def fetch_reviews(db_path="feedback.db"):
    """
    Fetches all customer reviews from the SQLite database.
    
    Assumes:
    - Database file is at db_path (e.g., 'feedback.db')
    - A table named 'reviews'
    - A column named 'review_text' containing the review.
    
    If your schema is different, you MUST update the SQL query below.
    """
    reviews = []
    # Using a standard library, no 'extra' installs needed
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # --- UPDATE THIS QUERY IF YOUR TABLE/COLUMN NAMES ARE DIFFERENT ---
        sql_query = "SELECT review_text FROM reviews"
        # ---
        
        cursor.execute(sql_query)
        rows = cursor.fetchall()
        reviews = [row[0] for row in rows if row[0]] # Get first column of each row
        
    except sqlite3.Error as e:
        print(f"--- DATABASE ERROR ---")
        print(f"Error connecting to or reading from '{db_path}': {e}")
        print("Please ensure the file exists and the table/column names are correct.")
        print(f"(Expected table 'reviews', column 'review_text')")
        print("----------------------")
    finally:
        if 'conn' in locals() and conn:
            conn.close()
            
    return reviews

# --- 3. Sentiment Analysis and Aspect Extraction Function ---
def analyze_review_with_openai(review_text):
    """
    Performs sentiment analysis and aspect extraction using OpenAI API.
    
    Returns a dictionary with 'sentiment' and 'aspects', or None on error.
    """
    if not client:
        print("OpenAI client not initialized. Skipping analysis.")
        return {"sentiment": "error", "aspects": []}

    system_prompt = """
    You are an expert product review analyst for the Apple Vision Pro.
    Analyze the customer review provided by the user.
    
    Respond ONLY with a JSON object following this exact schema:
    {
      "sentiment": "positive" | "negative" | "neutral",
      "aspects": [
        {
          "feature": "specific product part (e.g., 'display', 'battery life', 'comfort', 'price', 'software', 'Persona')",
          "opinion": "a brief quote or summary of the user's feeling (e.g., 'amazingly clear', 'too heavy', 'uncomfortable', 'very expensive', 'buggy')"
        }
      ]
    }
    
    If no specific aspects are mentioned, return an empty list for "aspects".
    The "feature" should be a generalized category.
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4o", # Using a powerful model for better JSON adherence
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": review_text}
            ]
        )
        
        result_json_string = response.choices[0].message.content
        data = json.loads(result_json_string)
        
        # Basic validation
        if 'sentiment' not in data or 'aspects' not in data:
            print(f"Warning: Unexpected JSON format from API. Got: {result_json_string}")
            return {"sentiment": "error", "aspects": []}
            
        return data
        
    except Exception as e:
        print(f"Error calling OpenAI API or parsing JSON: {e}")
        print(f"Failed Review: {review_text[:50]}...")
        return {"sentiment": "error", "aspects": []}

# --- 4. Main Analysis and Reporting Function ---
def main():
    print("Starting Customer Feedback Analysis for Apple Vision Pro...")
    
    # 1. Fetch Data
    reviews = fetch_reviews()
    if not reviews:
        print("No reviews found. Exiting.")
        return
        
    total_reviews = len(reviews)
    print(f"Successfully fetched {total_reviews} reviews from 'feedback.db'.")
    
    if not client:
        print("OpenAI client is not configured. Please set OPENAI_API_KEY. Exiting.")
        return

    # 2. Analyze Data
    print(f"Beginning analysis of {total_reviews} reviews (this may take a while)...")
    all_results = []
    for i, review in enumerate(reviews):
        print(f"  Analyzing review {i+1}/{total_reviews}...")
        result = analyze_review_with_openai(review)
        all_results.append(result)

    print("...Analysis complete.")

    # 3. Aggregate Results
    sentiment_counts = Counter([r['sentiment'] for r in all_results if r])
    positive_aspects = Counter()
    negative_aspects = Counter()
    positive_opinions = {}
    negative_opinions = {}

    for result in all_results:
        if not result or result['sentiment'] == 'error':
            continue
            
        sentiment = result.get('sentiment')
        for aspect in result.get('aspects', []):
            # Normalize feature name (e.g., "Display " -> "display")
            feature = aspect.get('feature', 'unknown').lower().strip()
            opinion = aspect.get('opinion', 'no opinion')
            
            if sentiment == 'positive':
                positive_aspects[feature] += 1
                if feature not in positive_opinions:
                    positive_opinions[feature] = []
                positive_opinions[feature].append(opinion)
            elif sentiment == 'negative':
                negative_aspects[feature] += 1
                if feature not in negative_opinions:
                    negative_opinions[feature] = []
                negative_opinions[feature].append(opinion)

    # 4. Data Presentation (Text-Based)
    print("\n" + "="*50)
    print(" Apple Vision Pro Customer Feedback Analysis Report ")
    print("="*50 + "\n")

    # --- Objective 1 & 3: Sentiment Distribution ---
    print("1. Sentiment Distribution")
    print("---------------------------")
    if total_reviews > 0:
        for sentiment, count in sentiment_counts.items():
            if sentiment == 'error': continue
            percentage = (count / total_reviews) * 100
            bar = "#" * int(percentage / 2) # Simple text-based bar
            print(f"  {sentiment.capitalize():<10}: {count:>3} / {total_reviews} ({percentage:5.1f}%) | {bar}")
    else:
        print("  No review data to process.")
    
    # --- Objective 2 & 3: Aspect Analysis ---
    print("\n2. Key Aspect Analysis")
    print("------------------------")
    
    print("\n  What Customers LIKE (Top 5 Positive Aspects):")
    if not positive_aspects:
        print("    - No specific positive aspects were extracted.")
    else:
        for feature, count in positive_aspects.most_common(5):
            print(f"    - {feature.capitalize()} ({count} mentions)")
            # Show a sample opinion
            if feature in positive_opinions:
                print(f"      > Sample feedback: \"{positive_opinions[feature][0]}\"")

    print("\n  What Customers DISLIKE (Top 5 Negative Aspects):")
    if not negative_aspects:
        print("    - No specific negative aspects were extracted.")
    else:
        for feature, count in negative_aspects.most_common(5):
            print(f"    - {feature.capitalize()} ({count} mentions)")
            # Show a sample opinion
            if feature in negative_opinions:
                print(f"      > Sample feedback: \"{negative_opinions[feature][0]}\"")

    # --- Objective 4: Insights and Recommendations ---
    print("\n3. Insights & Recommendations")
    print("-------------------------------")
    
    print("  Insights:")
    if not sentiment_counts:
        print("    - No data for insights.")
    else:
        most_common_sentiment = sentiment_counts.most_common(1)[0]
        print(f"    - Overall sentiment is primarily {most_common_sentiment[0]} ({most_common_sentiment[1]} reviews).")
        
        if positive_aspects:
            top_positive = positive_aspects.most_common(1)[0][0]
            print(f"    - The biggest strength and 'wow' factor appears to be the '{top_positive.capitalize()}'.")
        
        if negative_aspects:
            top_negative = negative_aspects.most_common(1)[0][0]
            print(f"    - The most significant pain point for customers is '{top_negative.capitalize()}'.")

    print("\n  Actionable Recommendations:")
    if positive_aspects:
        top_positive = positive_aspects.most_common(1)[0][0]
        print(f"    1. (Marketing) Emphasize the '{top_positive.capitalize()}' in all new marketing campaigns. It's a proven winner.")
    
    if negative_aspects:
        top_negative = negative_aspects.most_common(1)[0][0]
        print(f"    2. (R&D) Form a tiger team to immediately address improvements for '{top_negative.capitalize()}'. This is the top priority for V2.")
    
    print("    3. (Product) Analyze 'neutral' reviews to understand what features or fixes would convert these users into 'positive' advocates.")
    
    print("\n" + "="*50)
    print(" End of Report ")
    print("="*50 + "\n")

    # Save full results to a JSON file for deeper analysis
    try:
        with open("full_analysis_results.json", "w") as f:
            json.dump(all_results, f, indent=2)
        print("Full analysis results saved to 'full_analysis_results.json'")
    except Exception as e:
        print(f"Could not save full results: {e}")


# --- Optional Visualization Code ---
"""
================================================================================
OPTIONAL VISUALIZATION FUNCTION

To use this, you MUST install extra libraries:
pip install matplotlib wordcloud

Then, uncomment the function below AND the function call at the end of main().
================================================================================

import matplotlib.pyplot as plt
from wordcloud import WordCloud

def create_visualizations(sentiment_counts, positive_aspects, negative_aspects, all_results):
    print("Generating visualizations...")
    
    # --- 1. Sentiment Distribution Bar Chart ---
    sentiments = [s for s in sentiment_counts.keys() if s != 'error']
    counts = [sentiment_counts[s] for s in sentiments]
    colors = ['#4CAF50' if s == 'positive' else '#F44336' if s == 'negative' else '#FFC107' for s in sentiments]
    
    plt.figure(figsize=(8, 5))
    plt.bar(sentiments, counts, color=colors)
    plt.title('Customer Sentiment Distribution')
    plt.ylabel('Number of Reviews')
    plt.savefig('sentiment_distribution.png')
    print("Saved 'sentiment_distribution.png'")
    plt.close()

    # --- 2. Top Positive/Negative Aspects Bar Charts ---
    def create_aspect_chart(aspect_counter, title, filename, color):
        if not aspect_counter:
            return
        
        top_5_aspects = aspect_counter.most_common(5)
        features = [item[0] for item in reversed(top_5_aspects)]
        counts = [item[1] for item in reversed(top_5_aspects)]
        
        plt.figure(figsize=(10, 6))
        plt.barh(features, counts, color=color)
        plt.title(title)
        plt.xlabel('Number of Mentions')
        plt.tight_layout()
        plt.savefig(filename)
        print(f"Saved '{filename}'")
        plt.close()

    create_aspect_chart(positive_aspects, 'Top 5 Positive Aspects', 'positive_aspects.png', '#4CAF50')
    create_aspect_chart(negative_aspects, 'Top 5 Negative Aspects', 'negative_aspects.png', '#F44336')

    # --- 3. Word Clouds ---
    def create_word_cloud(text_data, filename):
        if not text_data:
            return
            
        wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text_data)
        plt.figure(figsize=(10, 5))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.savefig(filename)
        print(f"Saved '{filename}'")
        plt.close()
    
    # Create word clouds from the FEATURE names, weighted by count
    pos_words = " ".join([feature for feature, count in positive_aspects.items() for _ in range(count)])
    neg_words = " ".join([feature for feature, count in negative_aspects.items() for _ in range(count)])
    
    if pos_words:
        create_word_cloud(pos_words, 'positive_word_cloud.png')
    if neg_words:
        create_word_cloud(neg_words, 'negative_word_cloud.png')

"""
# --- End of Optional Code ---


if __name__ == "__main__":
    if client:
        main()
    else:
        print("\nAnalysis cannot run. Please set the OPENAI_API_KEY environment variable and try again.")
