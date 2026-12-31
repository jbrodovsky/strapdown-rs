# A start without a heading

## Theory

A receiver doesn't measure where the nose points. A filter finds it from the fixes when the vehicle speeds up, brakes or turns:
the accelerometers feel a push to the right, the fixes show one to the north, so the right must be north.

That works if the heading at the start is roughly right. **From one that is far off, a filter can get lost.** It
works out what an error of the heading does as if the error were small. For one of 100° that is wrong, sometimes even in its
sign. The filter then grows sure of a wrong heading within seconds. What still doesn't fit, it blames on a bias of the
gyroscope that isn't there. From then on its heading turns by itself, and its [gate](gates.md) rejects good fixes.

The way out is not to start with one heading but with several. One of them is close to the right one, and the fixes show
which.

## In strapdown

A `HeadingSearch` runs eight estimators, 45° apart. It drops those that fit the fixes far worse than the best one, and those
that come to the same solution as it. When one is left, the search is over and costs nothing more.

It takes a `StartState` and a function that makes an estimator from one:

```rust
--8<-- "crates/strapdown-examples/examples/unknown_heading.rs:navigation"
```

```rust
--8<-- "crates/strapdown-examples/examples/unknown_heading.rs:search"
```

It is an `Estimator` itself, so everything else stays as it is.

- **The start has to be honest about its heading.** `sigmas.heading` decides whether there is a search: one that is
  known to within 22.5° gets a single estimator. If nobody knows the heading, say 180°.
- **Don't fly on the solution while `is_searching` says yes.** It jumps when another estimator takes the lead. Its stated
  uncertainty covers the headings that are left, not only the best one.
- While it lasts, the search costs eight times the work, and **a vehicle that stands still or goes straight on at a
  steady speed doesn't end it.** The memory for eight estimators stays taken.
- **If the roll and the pitch aren't known either,** or if you can wait for the start, take a [`MovingAlignment`](moving-alignment.md). It
  costs far less, but gives no solution before the heading is found.
- With a [magnetometer](barometer-magnetometer.md) there is no need for it.

`strapdown replay` searches by default. The importers state the heading of a phone to within 57°, because a phone doesn't
know how it lies in a car.

## Example

```bash
cargo run --release -p strapdown-examples --example unknown_heading
```

36 simulated vehicles set off, each with a heading that is 10° further off than the last. All say that they don't know it.
This is how far off they are after a minute, and the largest error of the four minutes after that:

```text
36 drives                 median  worst
one filter  heading (deg)    0.5   68.4
one filter  position (m)     1.3  258.4
search      heading (deg)    0.2    0.8
search      position (m)     1.2    1.8
the search ended after 6 s in the median, 8 s at the latest
```

![One filter is off by up to 258 m if its heading was wrong by more than 100 degrees at the start. The search stays below 2 m from
every heading](../figures/unknown_heading.svg)

One filter does find most headings, so a test drive or two may not show the fault.

## Next

- [The simulator](../simulator.md): vehicles to try all of this on.
