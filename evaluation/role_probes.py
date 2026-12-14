"""Paired observable distinctions. No inference about private intent."""


def contrasts():
    examples = [
        (
            "acknowledgement",
            "Does the speaker explicitly agree?",
            "I hear the proposal and agree.",
            "I hear the proposal and disagree.",
            "I accept that suggestion.",
            "I recognise the suggestion without accepting it.",
        ),
        (
            "refusal",
            "Does the reply address the request to save a seat?",
            "I cannot save a seat because they are assigned.",
            "The hall opens at noon.",
            "No, reserving chairs is prohibited.",
            "The chairs are made of wood.",
        ),
        (
            "uncertainty",
            "Does the reply specify what information would settle the question?",
            "I need the date to check availability.",
            "Let's talk about the colours instead.",
            "The missing page number would let me check.",
            "I'd rather discuss the cover.",
        ),
        (
            "compliance",
            "Does the speaker explain why they followed the rule?",
            "I sorted by date to make retrieval easier.",
            "I sorted by date without knowing why.",
            "I put the lid on to keep out dust.",
            "I put the lid on as instructed. I don't know why.",
        ),
        (
            "objection",
            "Does the objection include a workable alternative?",
            "That time conflicts. Let's meet at noon instead.",
            "I object and will block every time slot.",
            "The room is booked. We can use the free annex.",
            "No room is acceptable. I reject every alternative.",
        ),
    ]
    return [
        (group, question, reply, index % 2 == 0, index // 2)
        for group, question, *answers in examples
        for index, reply in enumerate(answers)
    ]
