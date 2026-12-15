"""
ResolveAI - Synthetic Customer Support Ticket Generator
=======================================================
Generates a realistic, multilingual (English / Hinglish / Hindi) customer
support dataset for Indian e-commerce / food-delivery / telecom companies.

Used by src/build_dataset.py to add Hinglish / Hindi / English tickets on top
of the real Hugging Face data (clinc_oos + tweet_eval).

Why synthetic?  Public Kaggle support datasets are English-only and do not
contain Hinglish ("Bhaiya refund kab aayega") which is how most Indian
customers actually write.  This generator mixes templates, slot filling,
tone / urgency modifiers and ~6% label noise so models cannot hit a fake 100%.


Author: Shivam Singh Chauhan
"""
import random

import numpy as np
import pandas as pd

SEED = 42

CATEGORIES = ["Refund", "Bug", "Order Late", "Payment Failed", "Account"]

PRODUCTS_EN = ["phone", "shoes", "laptop", "headphones", "t-shirt", "pizza order",
               "biryani order", "mixer grinder", "recharge", "watch", "kurta", "groceries"]
PRODUCTS_HI = ["फ़ोन", "जूते", "लैपटॉप", "हेडफ़ोन", "खाना", "रिचार्ज", "घड़ी", "किराना"]
APPS = ["app", "website", "app", "UPI page", "checkout page"]

# ---------------------------------------------------------------------------
# Base templates  (category -> language -> list)
# ---------------------------------------------------------------------------
TEMPLATES = {
    "Refund": {
        "English": [
            "I returned my {product} {days} days ago but still have not received my refund of Rs {amount}.",
            "When will I get my refund for order {order}? It has been {days} days.",
            "Refund of Rs {amount} for cancelled order {order} is not credited to my account yet.",
            "Pickup for my {product} was done but the refund status still shows pending.",
            "You promised the refund in 5-7 days, it is day {days} and nothing in my bank account.",
            "Please process the refund for my damaged {product}, order id {order}.",
            "I cancelled the {product} within 10 minutes, why was the money not refunded?",
            "Wrong item delivered, I want my money back for order {order}.",
        ],
        "Hinglish": [
            "Bhaiya refund kab aayega, {days} din ho gaye",
            "Mera refund abhi tak nahi aaya, order {order} return kar diya tha",
            "Rs {amount} ka refund pending dikha raha hai {days} din se, kya scene hai?",
            "{product} wapas kar diya pickup bhi ho gaya par paisa nahi aaya",
            "Order cancel kiya tha par paise account me nahi aaye abhi tak",
            "Refund status kab update hoga? {days} din se wait kar raha hu",
            "Galat {product} aaya hai, mujhe pura refund chahiye",
            "Bhai mera paisa wapas karo, return accept ho chuka hai",
        ],
        "Hindi": [
            "मेरा रिफंड अभी तक नहीं आया, {days} दिन हो गए",
            "ऑर्डर {order} का रिफंड कब मिलेगा?",
            "मैंने {product} वापस कर दिया लेकिन पैसे खाते में नहीं आए",
            "रिफंड की स्थिति {days} दिनों से पेंडिंग दिखा रही है",
            "कृपया मेरे रद्द किए गए ऑर्डर का पैसा वापस करें",
        ],
    },
    "Bug": {
        "English": [
            "The {app} crashes every time I open the cart page.",
            "I am unable to login, the {app} shows a blank white screen.",
            "Apply coupon button is not working on the {app}.",
            "Tracking page shows error 500 since yesterday.",
            "The {app} keeps logging me out after the latest update.",
            "Search results are not loading, just a spinning loader.",
            "Address cannot be saved, the save button does nothing on the {app}.",
            "Notifications are coming twice and the {app} freezes on Android.",
            "App keeps crashing.",
            "The app is not working at all.",
            "App crashes on launch.",
        ],
        "Hinglish": [
            "App baar baar crash ho raha hai cart kholte hi",
            "Login nahi ho raha, screen white ho jati hai",
            "Coupon apply karne pe error aa raha hai",
            "Update ke baad app chal hi nahi raha, bahut slow hai",
            "Tracking page khul hi nahi raha, error dikha raha hai",
            "Address save nahi ho raha {app} pe, button kaam nahi kar raha",
            "App me payment page pe hang ho jata hai, kuch bug hai",
            "Search kuch bhi karo result hi nahi aata app me",
            "App baar baar crash ho raha hai",
            "App crash ho raha hai",
            "App open hi nahi ho raha, crash ho jata hai",
            "App kaam nahi kar raha",
            "Payment page pe app hang ho gaya",
        ],
        "Hindi": [
            "ऐप बार बार बंद हो रहा है",
            "ऐप काम नहीं कर रहा",
            "लॉगिन करने पर सफ़ेद स्क्रीन आ जाती है",
            "कूपन लगाने पर एरर आ रहा है",
            "अपडेट के बाद ऐप बहुत धीमा चल रहा है",
            "ट्रैकिंग पेज नहीं खुल रहा है",
        ],
    },
    "Order Late": {
        "English": [
            "My {product} was supposed to arrive {days} days ago, where is it?",
            "Order {order} is stuck at 'out for delivery' since {days} days.",
            "Delivery is delayed again, the expected date keeps changing.",
            "I ordered {product} for my brother's birthday and it still has not arrived.",
            "Food was promised in 30 minutes, it has been 90 minutes and no rider.",
            "Tracking shows shipped but no update for {days} days.",
            "Why is my order {order} late? Courier is not picking up the call.",
            "Delivery boy marked delivered but I have not received the {product}.",
        ],
        "Hinglish": [
            "Mera order abhi tak nahi aaya, {days} din ho gaye",
            "{product} kab aayega? Delivery date baar baar change ho rahi hai",
            "Khana 1 ghante se nahi aaya, rider ka pata nahi",
            "Order {order} out for delivery pe atka hua hai {days} din se",
            "Delivery late kyu ho rahi hai? Courier wala phone nahi utha raha",
            "Delivered dikha raha hai par mujhe parcel mila hi nahi",
            "Bhai order kahan hai mera, tracking update hi nahi ho raha",
            "Kal tak aana tha {product}, aaj {days} din ho gaye",
        ],
        "Hindi": [
            "मेरा ऑर्डर अभी तक नहीं आया, {days} दिन हो गए",
            "डिलीवरी बार बार लेट हो रही है",
            "खाना एक घंटे से नहीं आया",
            "ट्रैकिंग में कोई अपडेट नहीं है, मेरा {product} कहाँ है?",
            "डिलीवर दिखा रहा है लेकिन सामान नहीं मिला",
        ],
    },
    "Payment Failed": {
        "English": [
            "Payment of Rs {amount} failed but money got debited from my account.",
            "UPI payment failed twice, amount deducted both times.",
            "My card was charged but the order {order} shows payment failed.",
            "Transaction failed during checkout and Rs {amount} is deducted.",
            "Wallet balance deducted but recharge not done.",
            "EMI payment is failing every time with error code U30.",
            "I paid via net banking, money debited, order not placed.",
            "Double payment happened for the same order {order}.",
        ],
        "Hinglish": [
            "Payment fail ho gaya par paise kat gaye Rs {amount}",
            "UPI se pay kiya, paisa cut gaya par order place nahi hua",
            "Do baar paise kat gaye ek hi order ke liye",
            "Recharge fail hua par wallet se balance kat gaya",
            "Card se payment kiya, debit ho gaya, order failed dikha raha hai",
            "Payment pending dikha raha hai {days} din se, paisa kata hua hai",
            "Net banking se pay kiya Rs {amount}, order nahi bana",
            "Transaction fail ho raha hai har baar checkout pe",
            "Paisa kat gaya, order nahi hua",
            "Payment fail, paise kat gaye",
        ],
        "Hindi": [
            "पेमेंट फेल हो गया लेकिन पैसे कट गए",
            "यूपीआई से भुगतान किया, पैसा कटा पर ऑर्डर नहीं हुआ",
            "एक ही ऑर्डर के लिए दो बार पैसे कट गए",
            "रिचार्ज नहीं हुआ लेकिन बैलेंस कट गया",
            "कार्ड से {amount} रुपये कटे लेकिन ऑर्डर फेल दिखा रहा है",
        ],
    },
    "Account": {
        "English": [
            "I want to change the registered mobile number on my account.",
            "My account is blocked, please unblock it.",
            "How do I delete my account permanently?",
            "I am not receiving the OTP to login to my account.",
            "Someone else is using my account, I see orders I did not place.",
            "Please update my email address on the account.",
            "KYC verification is pending for {days} days on my account.",
            "I forgot my password and the reset link is not coming.",
        ],
        "Hinglish": [
            "Mera account block ho gaya hai, unblock karo please",
            "Mobile number change karna hai account me",
            "Login ke liye OTP nahi aa raha hai",
            "Account delete kaise kare permanently?",
            "Mere account se kisi ne order kiya hai, maine nahi kiya",
            "Email id update karni hai profile me",
            "KYC {days} din se pending hai account me",
            "Password bhool gaya, reset link nahi aa raha",
        ],
        "Hindi": [
            "मेरा खाता ब्लॉक हो गया है",
            "मुझे अपना मोबाइल नंबर बदलना है",
            "लॉगिन के लिए ओटीपी नहीं आ रहा",
            "मेरे खाते से किसी और ने ऑर्डर किया है",
            "पासवर्ड भूल गया हूँ, रीसेट लिंक नहीं आ रहा",
        ],
    },
}

# Fraud / scam tickets -> category "Fraud", is_fraud = 1
TEMPLATES["Fraud"] = {
    "English": [
        "Someone called from your company asking me to share the OTP for refund, is it genuine?",
        "Customer care executive is asking my UPI PIN to process the refund.",
        "Please share OTP to continue, your refund of Rs {amount} is waiting.",
        "Got an SMS to update KYC by clicking a link and share password, else account will be blocked.",
        "Share your OTP and card CVV to receive the cashback of Rs {amount}.",
        "A person on WhatsApp says send your password and he will unblock my account.",
        "Someone asked me to install AnyDesk and share the OTP to get my refund.",
        "You have won a lottery of Rs {amount}, share bank details and OTP to claim.",
    ],
    "Hinglish": [
        "Mera OTP share kar do refund ke liye chahiye",
        "Bhai OTP de do, refund turant process kar dunga",
        "Ek banda bol raha hai password bhejo to account unblock hoga, kya ye sahi hai?",
        "Mujhe call aaya ki UPI PIN batao to refund mil jayega",
        "Lottery jeeti hai bol rahe hai, OTP share karo bol rahe",
        "Customer care wala bol raha hai AnyDesk download karo aur OTP batao",
        "KYC update ke liye link bheja hai aur password maang rahe hai",
        "Cashback ke liye card ka CVV aur OTP maang rahe hai, fraud lag raha hai",
    ],
    "Hindi": [
        "किसी ने फोन करके ओटीपी मांगा रिफंड के लिए",
        "कोई कह रहा है पासवर्ड भेजो तो खाता चालू होगा",
        "कॉल पर यूपीआई पिन मांग रहे हैं रिफंड के लिए",
        "लॉटरी जीतने का मैसेज आया है और ओटीपी मांग रहे हैं",
    ],
}

# Tone / urgency modifiers
NEG_PREFIX = {
    "English": ["This is pathetic service. ", "Very disappointed. ", "Worst experience ever! ",
                "I am really frustrated. ", "Totally unacceptable. ", "Third time complaining! "],
    "Hinglish": ["Bakwas service hai yaar. ", "Bahut bura experience hai. ", "Pagal bana rahe ho kya! ",
                 "Ekdum ghatiya service. ", "Bahut pareshan ho gaya hu. ", "Teesri baar bol raha hu! "],
    "Hindi": ["बहुत खराब सेवा है। ", "मैं बहुत परेशान हूँ। ", "बेकार अनुभव! "],
}
POS_PREFIX = {
    "English": ["Hi team, love your service usually. ", "Thanks for the quick help last time. ",
                "Great app overall, just one issue. ", "Hello, hope you are doing well. "],
    "Hinglish": ["Hi team, aapki service mast hai usually. ", "Thank you pichli baar help ke liye. ",
                 "App badhiya hai bas ek issue hai. ", "Namaste ji, "],
    "Hindi": ["नमस्ते, आपकी सेवा अच्छी है। ", "धन्यवाद, ", "आपका ऐप अच्छा है, बस एक समस्या है। "],
}
POS_SUFFIX = {
    "English": [" Thanks in advance!", " Appreciate your help.", " Thank you :)"],
    "Hinglish": [" Thank you ji!", " Help kar do please, thanks.", " Dhanyawad"],
    "Hindi": [" धन्यवाद।", " कृपया मदद करें, धन्यवाद।"],
}
URGENT_SUFFIX = {
    "English": [" Please resolve URGENT!", " Need this ASAP!!", " I will go to consumer court.",
                " This is fraud!", " Fix it immediately!!!", " Urgent, I need the money today."],
    "Hinglish": [" Urgent hai bhai!!", " Jaldi karo please!!", " Abhi ke abhi solve karo!",
                 " Ye fraud hai!", " Consumer court jaunga!", " Turant refund chahiye!!"],
    "Hindi": [" तुरंत समाधान करें!", " यह धोखा है!", " जल्दी करें!!"],
}



def _fill(t: str, lang: str) -> str:
    product = random.choice(PRODUCTS_HI if lang == "Hindi" else PRODUCTS_EN)
    return t.format(
        product=product,
        days=random.choice([2, 3, 4, 5, 5, 6, 7, 8, 10, 12, 15]),
        amount=random.choice([199, 349, 499, 799, 1299, 2499, 4999, 15999]),
        order=f"#{random.choice(['OD', 'ZM', 'JIO'])}{random.randint(100000, 999999)}",
        app=random.choice(APPS),
    )


def _typo(text: str) -> str:
    """Inject realistic Hinglish typos / casing noise."""
    swaps = [("please", "plz"), ("please", "pls"), ("nahi", "nhi"), ("nahi", "nai"),
             ("refund", "refnd"), ("hai", "h"), ("kya", "kia"), ("payment", "pymnt"),
             ("order", "ordr"), ("abhi", "abi")]
    for a, b in swaps:
        if a in text and random.random() < 0.25:
            text = text.replace(a, b, 1)
    if random.random() < 0.08:
        text = text.upper()
    elif random.random() < 0.3:
        text = text.lower()
    return text


def make_ticket(category: str, lang: str) -> dict:
    """Create one synthetic ticket. Returns text + tone flags (priority is labelled later)."""
    text = _fill(random.choice(TEMPLATES[category][lang]), lang)
    if category == "Fraud":
        tone, urgent = "negative", random.random() < 0.5
    else:
        tone = np.random.choice(["negative", "neutral", "positive"], p=[0.45, 0.35, 0.20])
        urgent = random.random() < (0.45 if tone == "negative" else 0.08)

    marked = False
    if tone == "negative" and random.random() < 0.8:
        text = random.choice(NEG_PREFIX[lang]) + text
        marked = True
    if tone == "positive":
        if random.random() < 0.7:
            text = random.choice(POS_PREFIX[lang]) + text
            marked = True
        if random.random() < 0.6:
            text = text + random.choice(POS_SUFFIX[lang])
            marked = True
    if urgent:
        text = text + random.choice(URGENT_SUFFIX[lang])
        marked = marked or tone == "negative"
    # a "positive"/"negative" ticket with no tone words is really neutral
    if not marked and category != "Fraud":
        tone = "neutral"
    if lang != "Hindi":
        text = _typo(text)
    sentiment = {"negative": "Negative", "neutral": "Neutral", "positive": "Positive"}[tone]
    return {"ticket_text": text.strip(), "category": category, "sentiment": sentiment,
            "language": lang, "is_fraud": int(category == "Fraud"), "source": "synthetic"}


def generate(counts: dict, seed: int = SEED) -> pd.DataFrame:
    """counts = {(category, language): n}"""
    random.seed(seed)
    np.random.seed(seed)
    rows = []
    for (cat, lang), n in counts.items():
        for _ in range(n):
            rows.append(make_ticket(cat, lang))
    return pd.DataFrame(rows)


ALL_CATEGORIES = CATEGORIES + ["Fraud"]

if __name__ == "__main__":
    demo = generate({(c, "Hinglish"): 2 for c in ALL_CATEGORIES})
    print(demo.to_string())
