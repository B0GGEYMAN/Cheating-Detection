"""Works out what the report says about each day of one student. app.py reads the rows and writes the page."""

import datetime
import itertools

GAP = 10  # seconds without a new picture that count as "not seen"


def clock(seconds: float) -> str:
    return datetime.datetime.fromtimestamp(seconds).strftime("%H:%M:%S")


def length(seconds: float) -> str:
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes} min {rest} s" if minutes else f"{rest} s"


def sort_into_days(sign_ins: list[str], pictures: list[tuple], findings: list) -> dict[str, dict]:
    """Every day with a sign-in, a picture or a finding, in order. ``pictures`` holds (time, number of the sign-in)."""
    days = {}

    def day(date: str) -> dict:
        return days.setdefault(date, {"sign_ins": [], "pictures": [], "findings": []})

    for moment in sign_ins:
        day(moment[:10])["sign_ins"].append(moment)
    for time, sign_in in pictures:
        day(str(datetime.date.fromtimestamp(time)))["pictures"].append((time, sign_in))
    for finding in findings:
        day(finding["timestamp"][:10])["findings"].append(finding)
    return {date: describe_day(**days[date]) for date in sorted(days)}


def describe_day(sign_ins: list[str], pictures: list[tuple], findings: list) -> dict:
    """The facts about one day. The pictures are sorted by time."""
    facts = {"sign_ins": [moment[11:] for moment in sign_ins], "pictures": len(pictures), "findings": findings}
    if not pictures:
        return facts
    first, last = pictures[0][0], pictures[-1][0]
    # Waiting for the first picture is time not seen, too, for example while the camera is not allowed.
    signed_in = [datetime.datetime.fromisoformat(moment).timestamp() for moment in sign_ins[:1]]
    start = min(signed_in + [first])

    gaps, at_once = [], []
    for (before, older), (after, newer) in itertools.pairwise([(start, 0), *pictures]):
        if after - before > GAP:
            gaps.append((after - before, before))
        if newer < older:  # a picture from an older sign-in after one from a newer sign-in: both are in use
            at_once += [before, after]
    facts |= {"first": clock(first), "last": clock(last), "gaps": len(gaps)}
    if gaps:
        longest, began = max(gaps, key=lambda gap: gap[0])
        facts |= {"unseen": length(sum(gap for gap, _ in gaps)), "longest": length(longest), "began": clock(began)}
    if at_once:
        begin, end = at_once[0], at_once[-1]
        facts["at_once"] = {"for": length(end - begin), "begin": clock(begin), "end": clock(end)}
    return facts
