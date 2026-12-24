"""Generate a realistic synthetic dataset of spam and ham emails for training."""

from pathlib import Path
import random
import pandas as pd

SEED = 42

SPAM_SUBJECTS = [
    "URGENT: You have won {amount}!",
    "Claim your FREE {item} right now",
    "Action Required: Verify your {service} account immediately",
    "Congratulations! Selected for an exclusive {offer}",
    "Make {amount} per week working from home!",
    "Limited time offer: {discount}% OFF {item}",
    "Your {service} password expires in 24 hours",
    "Final Notice: Unclaimed {item} waiting for you",
    "Secret method to double your {asset} overnight",
    "Pre-approved for a {amount} instant loan - no credit check",
    "Hot singles in your area want to meet tonight",
    "Re: Your pending wire transfer of {amount}",
    "Exclusive VIP access: Buy {item} at lowest price ever",
    "Earn passive income with our AI {asset} bot",
    "Warning: Suspicious login detected on your {service} account",
]

SPAM_BODIES = [
    (
        "Dear valued winner, your email was randomly selected to receive {amount}. "
        "Click here immediately to claim your prize before it expires today. "
        "Reply with your bank account details and phone number to process the transfer."
    ),
    (
        "We noticed unusual activity on your {service} account. To prevent permanent "
        "suspension, verify your login credentials now by visiting http://secure-{slug}.example.com. "
        "Failure to act within 24 hours will lock your account."
    ),
    (
        "Stop missing out! Our proven {asset} trading system guarantees {discount}% returns "
        "every single week with zero risk. Join thousands of members earning {amount} monthly. "
        "Sign up free now and get a bonus {item}!"
    ),
    (
        "Flash sale ends tonight! Get {discount}% discount on genuine {item}. "
        "No prescription needed, fast discreet worldwide shipping. Order now and save big. "
        "Use promo code WIN{code} at checkout: http://deal-{slug}.example.com."
    ),
    (
        "You are pre-approved for an instant {amount} cash loan with 0% APR and bad credit OK. "
        "No paperwork, instant approval in 2 minutes. Click the link below to get cash "
        "deposited directly into your account today."
    ),
    (
        "Act now! This is your final reminder to claim your FREE {item} worth {amount}. "
        "Only 3 spots remaining. Text CLAIM to {code} or click here to confirm your shipping "
        "address and pay a small handling fee."
    ),
    (
        "Hi friend, I am a representative helping transfer {amount} from an unclaimed estate. "
        "I need a trustworthy partner to assist with this confidential transaction and you will "
        "receive 30% commission. Please reply urgently with your full name and ID."
    ),
    (
        "Congratulations! You unlocked a special {offer} exclusively for selected users. "
        "Claim your reward gift card now before midnight. Unsubscribe here if you prefer not "
        "to receive amazing daily cash opportunities."
    ),
]

HAM_SUBJECTS = [
    "Meeting notes: {topic} sync ({date})",
    "Re: {topic} project timeline",
    "Invitation: {topic} review on {date}",
    "Invoice #{code} for {month} services",
    "Weekly engineering digest - {date}",
    "Quick question about {topic}",
    "Receipt for your {service} order #{code}",
    "Flight confirmation: booking ref {code}",
    "Feedback requested: {topic} design doc",
    "Happy birthday! Dinner plans this weekend?",
    "Updated schedule for {month}",
    "Pull request #{code}: Fix edge case in {topic}",
    "Reminder: {service} appointment on {date}",
    "Thanks for your help yesterday",
    "Quarterly report draft attached",
]

HAM_BODIES = [
    (
        "Hi {name}, thanks for joining the {topic} meeting today. I attached the summary notes "
        "and action items for this sprint. Let me know if I missed anything before we share "
        "them with the rest of the team on {date}."
    ),
    (
        "Hello {name}, could you review the updated timeline for the {topic} release? "
        "I shifted the QA milestone by two days to give us time to address the staging feedback. "
        "Happy to hop on a quick call tomorrow morning if needed."
    ),
    (
        "Thank you for your recent {service} order. Your receipt #{code} is attached for your "
        "records. The package is scheduled to arrive by {date}. You can view tracking details "
        "anytime in your account dashboard."
    ),
    (
        "Hey {name}, are you still free for coffee or lunch on {date}? "
        "I'd love to catch up and hear how the new apartment is coming along. "
        "Let me know what time works best for you."
    ),
    (
        "Hi team, please find the {month} draft of the quarterly report linked in our shared folder. "
        "Please leave any comments or corrections on the {topic} section by Friday afternoon "
        "so we can finalize it ahead of Monday's review."
    ),
    (
        "Reminder: your upcoming {service} appointment is confirmed for {date} at 10:30 AM. "
        "If you need to reschedule or cancel, please reply to this email or call the front desk "
        "at least 24 hours in advance."
    ),
    (
        "I left a couple of comments on your pull request #{code} regarding error handling in "
        "the {topic} module. The tests pass locally and the overall structure looks really clean. "
        "Once those minor items are addressed, it is ready to merge."
    ),
    (
        "Hello {name}, here is your monthly invoice #{code} for {month}. "
        "No action is needed if you are enrolled in autopay. Please reach out to billing support "
        "if you have any questions about the line items."
    ),
]

AMOUNTS = ["$1,000,000", "$50,000", "$10,000", "$5,000", "$2,500", "$750,000"]
ITEMS = ["iPhone 17 Pro", "gift card", "luxury watch", "crypto wallet", "free tablet", "designer bag", "bonus voucher"]
SERVICES = ["PayPal", "Amazon", "Netflix", "Bank", "CloudMail", "Apple", "Microsoft", "FedEx", "Clinic", "University"]
OFFERS = ["cash reward", "VIP membership", "zero-fee credit card", "mystery bonus", "instant rebate"]
ASSETS = ["crypto", "Bitcoin", "forex", "stock", "NFT"]
DISCOUNTS = ["70", "80", "85", "90", "95"]
SLUGS = ["verify", "login-fix", "promo", "bonus-hub", "fast-cash", "claim-now"]
TOPICS = ["onboarding", "backend API", "analytics", "Q4 roadmap", "mobile app", "database migration", "billing", "search"]
NAMES = ["Alex", "Priya", "Sam", "Jordan", "Maya", "Liam", "Chen", "Elena", "Rohan", "Sarah"]
DATES = ["Monday", "Tuesday", "Wednesday", "Thursday", "May 14", "June 3", "July 22", "Oct 9", "next week"]
MONTHS = ["January", "February", "March", "April", "May", "June", "October", "November"]


def fill_template(template: str, rng: random.Random) -> str:
    return template.format(
        amount=rng.choice(AMOUNTS),
        item=rng.choice(ITEMS),
        service=rng.choice(SERVICES),
        offer=rng.choice(OFFERS),
        asset=rng.choice(ASSETS),
        discount=rng.choice(DISCOUNTS),
        slug=rng.choice(SLUGS),
        topic=rng.choice(TOPICS),
        name=rng.choice(NAMES),
        date=rng.choice(DATES),
        month=rng.choice(MONTHS),
        code=rng.randint(1000, 9999),
    )


def maybe_add_noise(text: str, label: str, rng: random.Random) -> str:
    """Add realistic phrasing variation so the task is not overly trivial."""
    spam_tails = [
        "",
        " Don't delay!",
        " 100% guaranteed satisfaction.",
        " Reply STOP to opt out.",
        " Exclusive offer expires soon.",
        " Forward to a friend for extra bonus.",
    ]
    ham_tails = [
        "",
        " Best regards,",
        " Thanks!",
        " Cheers,",
        " Sent from my phone.",
        " Let me know if you have any questions.",
    ]
    # Add occasional overlapping promotional/account wording to make boundary realistic
    if label == "spam" and rng.random() < 0.15:
        text = text.replace("URGENT:", "Reminder:")
    if label == "ham" and rng.random() < 0.12:
        text += " Special note: limited seats available for the team workshop, please claim your spot by Friday."
    return text + rng.choice(spam_tails if label == "spam" else ham_tails)


def generate_emails(n_spam: int = 600, n_ham: int = 750, seed: int = SEED) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []

    for _ in range(n_spam):
        subject = fill_template(rng.choice(SPAM_SUBJECTS), rng)
        body = maybe_add_noise(fill_template(rng.choice(SPAM_BODIES), rng), "spam", rng)
        rows.append({"label": "spam", "subject": subject, "body": body})

    for _ in range(n_ham):
        subject = fill_template(rng.choice(HAM_SUBJECTS), rng)
        body = maybe_add_noise(fill_template(rng.choice(HAM_BODIES), rng), "ham", rng)
        rows.append({"label": "ham", "subject": subject, "body": body})

    rng.shuffle(rows)
    return pd.DataFrame(rows)


def main() -> None:
    out_path = Path(__file__).parent / "emails.csv"
    df = generate_emails()
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} emails -> {out_path}")
    print(df["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
