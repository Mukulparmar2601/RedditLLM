import requests
import time
import re
from typing import List, Dict, Optional, Tuple
from loguru import logger


#ARCTIC SHIFT API CLIENT


class RedditDataLoader:
    """
    Loads Reddit data from Arctic Shift's free API.
    Searches across ALL of Reddit history (2005-2025).
    No API keys needed. No downloads. No month restrictions.
    """

    BASE_URL = "https://arctic-shift.photon-reddit.com/api"

    def __init__(self):
        self._request_interval = 1.5
        self._last_request_time = 0
        logger.info("RedditDataLoader initialized (Arctic Shift API)")

    def _rate_limit(self):
        elapsed = time.time() - self._last_request_time
        if elapsed < self._request_interval:
            time.sleep(self._request_interval - elapsed)
        self._last_request_time = time.time()

    SUBREDDIT_CATEGORIES = {
        "python|coding|programming|software|bug|code|developer|api|framework|backend|frontend": [
            "learnpython", "python", "programming", "webdev", "javascript",
            "java", "cpp", "rust", "golang", "devops", "sysadmin", "computerscience",
        ],
        "machine learning|ai|neural|deep learning|model|training|nlp|gpt|llm|data science": [
            "machinelearning", "datascience", "deeplearning", "artificial",
            "learnmachinelearning", "LanguageTechnology",
        ],
        "career|job|salary|interview|resume|hire|promotion|manager|work": [
            "cscareerquestions", "careerguidance", "jobs", "resumes",
            "experienceddevs", "entrepreneur",
        ],
        "money|invest|stock|budget|debt|retire|save|tax|mortgage|crypto": [
            "personalfinance", "financialindependence", "investing",
            "stocks", "realestate", "CryptoCurrency",
        ],
        "health|workout|gym|diet|weight|muscle|run|exercise|sleep|mental": [
            "fitness", "nutrition", "loseit", "running",
            "bodyweightfitness", "mentalhealth", "selfimprovement",
        ],
        "cook|recipe|food|meal|kitchen|bake|ingredient": [
            "cooking", "cookingforbeginners", "mealprep",
            "AskCulinary", "recipes",
        ],
        "science|physics|chemistry|biology|space|universe|quantum|evolution": [
            "askscience", "science", "physics", "chemistry",
            "biology", "space", "engineering",
        ],
        "history|war|ancient|century|civilization": [
            "askhistorians", "history", "todayilearned",
        ],
        "linux|ubuntu|windows|mac|os|terminal|command line": [
            "linux", "linux4noobs", "linuxmasterrace",
            "ubuntu", "sysadmin",
        ],
        "book|read|novel|author|writing|write": [
            "books", "writing", "suggestmeabook",
        ],
        "game|gaming|pc|console|steam|playstation|xbox|nintendo": [
            "gaming", "pcgaming", "Games", "truegaming",
        ],
        "movie|film|show|tv|series|netflix|watch": [
            "movies", "television", "MovieSuggestions",
        ],
        "travel|trip|vacation|country|city|flight|hotel|visa": [
            "travel", "solotravel", "backpacking",
        ],
        "relationship|dating|marriage|partner|love|breakup": [
            "relationships", "dating_advice", "socialskills",
        ],
        "college|university|degree|study|student|school|education|phd": [
            "college", "GradSchool", "languagelearning",
            "learnmath", "AskAcademia",
        ],
        "car|drive|vehicle|engine|mechanic|tire": [
            "cars", "MechanicAdvice", "Cartalk", "whatcarshouldIbuy",
        ],
        "dog|cat|pet|puppy|kitten|animal|vet": [
            "dogs", "cats", "pets", "AskVet",
        ],
        "music|guitar|piano|song|band|album|instrument": [
            "Music", "Guitar", "piano", "WeAreTheMusicMakers",
        ],
        "photo|camera|lens|portrait|landscape": [
            "photography", "cameras", "AskPhotography",
        ],
        "garden|plant|flower|soil|grow|seed": [
            "gardening", "plants", "houseplants",
        ],
        "legal|law|lawyer|sue|court|rights|contract": [
            "legaladvice", "law",
        ],
        "math|calculus|algebra|statistics|probability": [
            "math", "learnmath", "statistics",
        ],
        "parent|baby|child|toddler|pregnancy|kid": [
            "Parenting", "beyondthebump", "daddit", "Mommit",
        ],
        "move|relocate|apartment|rent|lease|landlord": [
            "moving", "ApartmentHacking", "landlord",
        ],
        "anxiety|depression|therapy|therapist|stress|lonely": [
            "mentalhealth", "anxiety", "depression",
        ],
        "coffee|tea|espresso|brew|cafe|latte|caffeine": [
            "Coffee", "espresso", "cafe", "tea",
        ],
        "car|drive|vehicle|engine|mechanic|tire|motor": [
            "cars", "MechanicAdvice", "Cartalk", "whatcarshouldIbuy",
        ],
        "dog|cat|pet|puppy|kitten|animal|vet": [
            "dogs", "cats", "pets", "AskVet",
        ],
        "guitar|piano|song|band|album|instrument|singing": [
            "Music", "Guitar", "piano", "WeAreTheMusicMakers", "singing",
        ],
        "photo|camera|lens|portrait|landscape": [
            "photography", "cameras", "AskPhotography",
        ],
        "garden|plant|flower|soil|grow|seed|lawn": [
            "gardening", "plants", "houseplants", "lawncare",
        ],
        "legal|law|lawyer|sue|court|rights|contract": [
            "legaladvice", "law",
        ],
        "parent|baby|child|toddler|pregnancy|kid|newborn": [
            "Parenting", "beyondthebump", "daddit", "Mommit",
        ],
        "apartment|rent|lease|landlord|roommate|housing": [
            "ApartmentHacking", "landlord", "housing",
        ],
        "anxiety|depression|therapy|therapist|stress|lonely|mental": [
            "mentalhealth", "anxiety", "depression",
        ],
        "phone|android|iphone|samsung|pixel|smartphone": [
            "Android", "iphone", "smartphones",
        ],
        "movie|film|show|tv|series|netflix|watch|cinema": [
            "movies", "television", "MovieSuggestions", "NetflixBestOf",
        ],
        "india|delhi|mumbai|bangalore|hyderabad|chennai|pune|kolkata|gurugram|gurgaon|noida": [
            "india", "IndiaTravel", "bangalore", "mumbai", "delhi",
            "hyderabad", "chennai", "pune", "kolkata", "gurgaon",
        ],
        "usa|america|new york|california|texas|florida|chicago|boston": [
            "AskAnAmerican", "usa", "nyc", "california", "texas",
        ],
        "uk|london|england|british|scotland": [
            "AskUK", "london", "unitedkingdom",
        ],
        "crypto|bitcoin|ethereum|blockchain|nft|defi": [
            "CryptoCurrency", "Bitcoin", "ethereum",
        ],
        "startup|founder|business|entrepreneur|side hustle|freelance": [
            "startups", "entrepreneur", "smallbusiness", "freelance",
        ],
        "resume|interview|hire|job search|career change": [
            "resumes", "jobs", "careerguidance", "cscareerquestions",
        ],
        "sleep|insomnia|nap|rest|tired|fatigue": [
            "sleep", "insomnia", "HealthyLiving",
        ],
        "fashion|clothes|style|outfit|shoes|sneaker": [
            "malefashionadvice", "femalefashionadvice", "Sneakers",
        ],
        "skincare|acne|sunscreen|moisturizer|skin": [
            "SkincareAddiction", "acne",
        ],
        "hair|haircut|haircare|balding|shampoo": [
            "Hair", "HaircareScience", "malehairadvice",
        ],
        "wine|beer|whiskey|cocktail|alcohol|drink": [
            "wine", "beer", "whiskey", "cocktails",
        ],
        "yoga|meditation|mindfulness|breathe": [
            "yoga", "Meditation", "mindfulness",
        ],
    }
    def _api_search(self, query, limit=100, subreddit="learnpython"):
        """Search posts in a SINGLE subreddit by title."""
        self._rate_limit()
        params = {
            "subreddit": subreddit,
            "title": query,
            "limit": min(limit, 100),
        }
        try:
            response = requests.get(
                f"{self.BASE_URL}/posts/search",
                params=params,
                timeout=30
            )
            response.raise_for_status()
            data = response.json().get("data", None)
            return data if data else []
        except Exception as e:
            logger.error("Arctic Shift posts search failed for r/{}: {}", subreddit, str(e))
            return []

    def _get_comments(self, post_id, subreddit, limit=50):
        """Fetch comments for a specific post."""
        self._rate_limit()
        try:
            response = requests.get(
                f"{self.BASE_URL}/comments/search",
                params={
                    "link_id": f"t3_{post_id}",
                    "subreddit": subreddit,
                    "limit": limit,
                },
                timeout=30
            )
            response.raise_for_status()
            data = response.json().get("data", None)
            return data if data else []
        except Exception as e:
            logger.error("Arctic Shift comments fetch failed: {}", str(e))
            return []

    def _discover_subreddits(self, query):
        self._rate_limit()
        try:
            # Extract key words to search as subreddit prefixes
            stopwords = {"what", "how", "why", "when", "where", "who", "which",
                         "is", "are", "the", "a", "to", "for", "of", "and", "or",
                         "in", "do", "does", "best", "way", "should", "can", "i",
                         "my", "me", "it", "this", "that", "place", "thing"}
            words = [w for w in query.lower().split() if w not in stopwords and len(w) > 2]

            discovered = []
            for word in words[:3]:
                response = requests.get(
                    f"{self.BASE_URL}/subreddits/search",
                    params={"subreddit_prefix": word, "limit": 5},
                    timeout=30
                )
                response.raise_for_status()
                data = response.json().get("data", None)
                if data:
                    for s in data:
                        name = s.get("display_name", "")
                        if name:
                            discovered.append(name)
                self._rate_limit()

            logger.info("Discovered subreddits for '{}': {}", query[:30], discovered)
            return discovered
        except Exception as e:
            logger.error("Subreddit discovery failed: {}", str(e))
            return []

    def _extract_search_terms(self, query):
        stopwords = {
            "what", "how", "why", "when", "where", "who", "which",
            "is", "are", "was", "were", "do", "does", "did",
            "the", "a", "an", "in", "on", "at", "to", "for",
            "of", "and", "or", "but", "not", "with", "from",
            "can", "could", "should", "would", "will",
            "i", "me", "my", "you", "your", "it", "its",
            "this", "that", "these", "those",
            "best", "good", "bad", "most", "really", "very",
            "place", "way", "thing", "people",
        }

        words = [w for w in query.lower().split() if w not in stopwords and len(w) > 2]

        search_terms = []

        # Full query first
        search_terms.append(query)

        # All meaningful words together
        if len(words) >= 2:
            search_terms.append(" ".join(words))

        # Pairs of consecutive words
        for i in range(len(words) - 1):
            pair = f"{words[i]} {words[i+1]}"
            if pair not in search_terms:
                search_terms.append(pair)

        # Individual words ONLY if they're specific (not generic)
        generic = {"learn", "start", "help", "make", "find", "give", "know", "need", "want"}
        for w in words:
            if w not in generic and w not in search_terms:
                search_terms.append(w)

        return search_terms

    def _get_relevant_subreddits(self, query):
        query_lower = query.lower()
        matched = []

        # Step 1: Keyword-based matching
        for keywords, subs in self.SUBREDDIT_CATEGORIES.items():
            for keyword in keywords.split("|"):
                if keyword in query_lower:
                    matched.extend(subs)
                    break

        # Step 2: Dynamic discovery with full query
        discovered = self._discover_subreddits(query)
        matched.extend(discovered)

        # Step 3: Discover using individual keywords from the query
        stopwords = {"what", "how", "why", "when", "where", "who", "which",
                     "is", "are", "the", "a", "to", "for", "of", "and", "or",
                     "in", "do", "does", "best", "way", "should", "can", "i",
                     "my", "me", "it", "this", "that", "not", "with", "from"}
        keywords = [w for w in query_lower.split() if w not in stopwords and len(w) > 2]
        for kw in keywords[:2]:
            extra = self._discover_subreddits(kw)
            matched.extend(extra)

        # Step 4: General fallbacks — searched last
        general = [
            "AskReddit", "explainlikeimfive", "NoStupidQuestions",
            "todayilearned", "LifeProTips", "YouShouldKnow",
            "answers", "TooAfraidToAsk",
        ]

        seen = set()
        result = []
        for sub in matched + general:
            if sub and sub not in seen:
                seen.add(sub)
                result.append(sub)
        return result

    def search_answers(self, query, subreddits=None, max_answers=500,
                       min_score=3, min_length=50):
        logger.info("Searching Arctic Shift for: '{}'", query)
        seen_ids = set()
        results = []

        subs_to_search = subreddits or self._get_relevant_subreddits(query)
        search_terms = self._extract_search_terms(query)

        general_subs = {
            "askreddit", "explainlikeimfive", "nostupidquestions",
            "todayilearned", "lifeprotips", "youshouldknow",
            "answers", "tooafraidtoask"
        }

        # Split into specific and general
        specific_subs = [s for s in subs_to_search if s.lower() not in general_subs]
        general_list = [s for s in subs_to_search if s.lower() in general_subs]

        # Search specific subreddits first
        for sub in specific_subs:
            if len(results) >= max_answers:
                break
            self._search_subreddit(sub, search_terms, results, seen_ids,
                                    min_score, min_length, max_answers)

        # Only search general subs if specific ones gave less than 20 results
        if len(results) < 20:
            logger.info("Only {} results from specific subs, checking general...", len(results))
            for sub in general_list:
                if len(results) >= max_answers:
                    break
                self._search_subreddit(sub, search_terms, results, seen_ids,
                                        min_score, min_length, max_answers)

        # Sort — boost specific subreddit answers
        for r in results:
            boost = 1.0 if r["subreddit"].lower() in general_subs else 2.0
            r["_sort"] = r["score"] * boost
        results.sort(key=lambda x: x["_sort"], reverse=True)
        for r in results:
            r.pop("_sort", None)

        logger.info("Found {} answers for: '{}'", len(results), query[:50])
        return results[:max_answers]

    def _search_subreddit(self, sub, search_terms, results, seen_ids,
                           min_score, min_length, max_answers):
        posts_found = []
        for term in search_terms:
            if posts_found:
                break
            posts = self._api_search(term, limit=20, subreddit=sub)
            if posts:
                posts_found = posts

        if not posts_found:
            return

        logger.info("  r/{}: {} posts found", sub, len(posts_found))

        for post in posts_found[:5]:
            if len(results) >= max_answers:
                break

            post_id = post.get("id", "")
            post_title = post.get("title", "")

            comments = self._get_comments(post_id, sub, limit=30)

            for item in comments:
                comment_id = item.get("id", "")
                if comment_id in seen_ids:
                    continue
                seen_ids.add(comment_id)

                body = item.get("body", "")
                score = item.get("score", 0)

                if len(body) < min_length:
                    continue
                if score < min_score:
                    continue
                if body in ["[deleted]", "[removed]"]:
                    continue

                results.append({
                    "text": body,
                    "score": score,
                    "subreddit": sub,
                    "post_title": post_title,
                    "url": f"https://reddit.com/r/{sub}/comments/{post_id}",
                    "created_utc": item.get("created_utc", 0),
                    "comment_id": comment_id
                })

    def bulk_load(self, topics, max_per_topic=200, subreddits=None, min_score=3):
        logger.info("Bulk loading {} topics", len(topics))
        all_results = []
        for topic in topics:
            answers = self.search_answers(
                query=topic, subreddits=subreddits,
                max_answers=max_per_topic, min_score=min_score
            )
            all_results.extend(answers)
            logger.info("  '{}': {} answers", topic, len(answers))
        logger.info("Bulk load complete: {} total answers", len(all_results))
        return all_results
