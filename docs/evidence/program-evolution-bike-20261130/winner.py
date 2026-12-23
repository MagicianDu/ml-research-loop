def forecast(hour, weekday, working, lag, worked):
    a = lag(168)
    b = lag(336)
    c = lag(504)
    d = lag(672)
    weekly = (a + b + c + d - min(a, b, c, d) - max(a, b, c, d)) / 2
    r1 = 1 - worked(24)
    r2 = 1 - worked(48)
    r3 = 1 - worked(72)
    r4 = 1 - worked(96)
    r5 = 1 - worked(120)
    r6 = 1 - worked(144)
    r7 = 1 - worked(168)
    rest = (r1*lag(24) + r2*lag(48) + r3*lag(72) + r4*lag(96) + r5*lag(120) + r6*lag(144) + r7*a) / max(1, r1+r2+r3+r4+r5+r6+r7)
    weekly = rest if working == 0 and weekday < 5 else weekly
    x = lag(24) if worked(24) == working else weekly
    y = lag(48) if worked(48) == working else weekly
    z = lag(72) if worked(72) == working else weekly
    near = min(1.8*weekly+12, max(0.5*weekly-8, (2*x+y+z)/4))
    spread = (max(a,b,c,d) - min(a,b,c,d)) / (weekly + 15)
    weight = min(0.72, max(0.24, 0.2 + 0.45 * spread))
    return (weekly * (1-weight) + weight * near) * 1.02
