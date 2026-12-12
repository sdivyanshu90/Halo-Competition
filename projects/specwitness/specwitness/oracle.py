"""Reference decisions authored independently from candidate expressions."""


def reference(family, cutoff, inputs):
    match family:
        case "shipping":
            if inputs["premium"]:
                return 0, "premium"
            return (0 if inputs["subtotal"] >= cutoff else 8), "shipping_minimum"
        case "discount":
            if inputs["clearance"]:
                return 0, "clearance"
            if inputs["units"] < cutoff:
                return 0, "bulk"
            return (inputs["units"] - cutoff + 1) * 2, "bulk"
        case "inventory":
            if inputs["state"] == "frozen":
                return "hold", "frozen"
            available = inputs["stock"] - inputs["reserved"]
            return ("order" if available < cutoff else "ready"), "reorder"
        case "scheduling":
            if inputs["holiday"]:
                return "closed", "holiday"
            finish = sum((inputs["start"], inputs["duration"]))
            return ("same_day" if finish <= cutoff else "next_day"), "finish"
        case "subscription":
            if inputs["state"] == "paused":
                return "paused", "pause"
            if inputs["state"] == "trial":
                return "trial", "trial"
            if inputs["failed_days"] >= cutoff and not inputs["grace"]:
                return "expired", "expiry"
            return "active", "expiry"
        case "delivery":
            if inputs["oversize"]:
                return "freight", "oversize"
            handling = 2 * inputs["distance"] + inputs["weight"]
            if handling == cutoff:
                return "consolidate", "consolidation"
            return "standard", "consolidation"
        case "warranty":
            if not inputs["receipt"]:
                return "manual_review", "receipt"
            wear = inputs["months"] + inputs["repairs"] * 2
            return ("expired" if wear >= cutoff else "covered"), "wear"
        case "quality":
            grade = inputs["grade"]
            if grade == "sample":
                return "archive", "sample"
            if grade == "sealed":
                return "sealed", "sample"
            if inputs["defects"] > 2 or inputs["score"] < cutoff:
                return "recheck", "quality"
            return "pass", "quality"
        case "expense":
            if inputs["payment"] == "company":
                return 0, "company"
            return min(cutoff, sum((inputs["fare"], inputs["fee"]))), "cap"
        case "membership":
            if inputs["level"] == "founder":
                return 9, "founder"
            net_visits = inputs["visits"] - inputs["credits"]
            return (1 if net_visits < cutoff else 4), "activity"
        case "museum":
            if inputs["group_type"] == "tour":
                return "guided", "tour"
            capacity = inputs["adults"] + inputs["adults"] + inputs["children"]
            return ("separate_rooms" if capacity > cutoff else "shared_room"), "room"
        case "rental":
            if inputs["canceled"]:
                return 0, "canceled"
            total = sum((inputs["days"] * 3, inputs["service_fee"]))
            return min(total, cutoff), "cap"
        case "freight":
            if inputs["permit"] != "ordinary":
                return {"inspection": "review", "waiver": "clear"}[inputs["permit"]], "permit"
            return ("queue" if inputs["gross"] < cutoff + inputs["crate"] * 2 else "express"), "scale"
        case "royalties":
            if inputs["void"]:
                return 0, "void"
            net = inputs["units"] - inputs["returns"]
            return max(net + net, cutoff), "minimum"
    raise ValueError(f"unknown reference family: {family}")
