"""Class 1-10 interactive-lab cases: (class, student query, tutor reply, acceptable lab types).

An empty set means no lab should be shown (greetings, praise, meta turns). Replies are written
the way the voice tutor speaks: short, conversational, often ending on a check question, and full
of incidental words ("note", "means", "change", "add") that must not pick a lab on their own.
"""

NONE: frozenset[str] = frozenset()


def T(*types: str) -> frozenset[str]:
    return frozenset(types)


CASES: list[tuple[str, str, str, frozenset[str]]] = [
    # ---------------- Class 1-2 ----------------
    ("CLASS_1", "How many apples are there?", "Let's count them together: one, two, three, four, five. There are 5 apples!", T("counting")),
    ("CLASS_1", "What is 3 plus 2?", "If you have 3 and add 2 more, you get 5. You can jump on a number line from 3, two steps forward, to land on 5.", T("number-line")),
    ("CLASS_1", "What is 9 minus 4?", "Start at 9 and take away 4. That leaves 5.", T("number-line")),
    ("CLASS_1", "Which shape is round?", "A circle is round. It has no corners and no straight sides.", T("circle", "shape-lab")),
    ("CLASS_1", "What time is it when the long hand is on 12 and the short hand is on 3?", "The short hour hand points to 3 and the long minute hand points to 12, so it is 3 o'clock.", T("clock-time")),
    ("CLASS_2", "What is the place value of 4 in 46?", "In 46, the 4 is in the tens place, so its value is 40. The 6 is in the ones place.", T("place-value")),
    ("CLASS_2", "What comes next: 2, 4, 6, 8?", "This pattern goes up by 2 each time, so the next number is 10.", T("pattern")),
    ("CLASS_2", "If I have a 10 rupee note and buy a toy for 7 rupees, how much change do I get?", "You pay 10 rupees and the toy costs 7 rupees, so you get 3 rupees back as change.", T("money")),
    ("CLASS_2", "What is 3 times 4?", "3 times 4 means 3 groups of 4. That is 4, 8, 12. So 3 times 4 is 12.", T("multiplication-grid")),
    ("CLASS_2", "Hi!", "Hello! I'm your maths tutor. What would you like to learn today?", NONE),
    # ---------------- Class 3 ----------------
    ("CLASS_3", "Share 12 sweets among 3 friends equally.", "If we share 12 sweets equally among 3 friends, each friend gets 4 sweets. 12 divided by 3 is 4.", T("bar-model")),
    ("CLASS_3", "What is half of a pizza?", "If a pizza is cut into 2 equal parts, one part is one half, written as 1/2.", T("fractions")),
    ("CLASS_3", "What is the 6 times table?", "The 6 times table goes 6, 12, 18, 24, 30. Each step adds 6.", T("multiplication-grid")),
    ("CLASS_3", "How many minutes are in an hour?", "There are 60 minutes in one hour. The minute hand goes all the way round the clock once.", T("clock-time")),
    ("CLASS_3", "Yes.", "Great! Let's try another one. What is 7 times 3?", T("multiplication-grid")),
    # ---------------- Class 4 ----------------
    ("CLASS_4", "What is the perimeter of a rectangle 5 cm by 3 cm?", "Perimeter is the distance around. For a rectangle, add all four sides: 5 + 3 + 5 + 3 = 16 cm.", T("area-resizer", "shape-lab")),
    ("CLASS_4", "What is 0.5 as a fraction?", "0.5 means 5 tenths, which is 5/10, and that simplifies to 1/2.", T("decimal-blocks", "fractions")),
    ("CLASS_4", "Does a square have symmetry?", "Yes! A square has 4 lines of symmetry. If you fold it along any of them, both halves match like a mirror.", T("symmetry")),
    ("CLASS_4", "What is the area of a square of side 4 cm?", "Area of a square is side times side, so 4 × 4 = 16 square centimetres.", T("shape-lab", "area-resizer")),
    ("CLASS_4", "Thank you", "You're welcome! You did really well today. Want to try one more?", NONE),
    # ---------------- Class 5 ----------------
    ("CLASS_5", "Add 1/4 and 2/4.", "Both have the same denominator 4, so add the numerators: 1 + 2 = 3. The answer is 3/4.", T("fractions")),
    ("CLASS_5", "What is 25% of 80?", "25 percent means 25 out of 100, which is one quarter. A quarter of 80 is 20.", T("percent-circle")),
    ("CLASS_5", "How many faces does a cube have?", "A cube has 6 faces, 12 edges and 8 corners. All its faces are squares.", T("mensuration-cube", "shape-lab")),
    ("CLASS_5", "What is a hexagon?", "A hexagon is a shape with 6 straight sides and 6 corners. A honeycomb cell is a hexagon.", T("shape-lab")),
    ("CLASS_5", "How many sides does a hexagon have?", "A hexagon has 6 sides.", T("shape-lab")),
    ("CLASS_5", "Is 3.75 bigger than 3.8?", "Compare the tenths digit: 3.75 has 7 tenths and 3.8 has 8 tenths, so 3.8 is bigger.", T("decimal-blocks")),
    # ---------------- Class 6 ----------------
    ("CLASS_6", "What is the HCF of 12 and 18?", "List the factors: 12 has 1, 2, 3, 4, 6, 12 and 18 has 1, 2, 3, 6, 9, 18. The highest common factor is 6.", T("factor-tree")),
    ("CLASS_6", "What is -3 + 5?", "Start at -3 on the number line and move 5 steps to the right. You land on 2.", T("integer-line", "number-line")),
    ("CLASS_6", "What is a ratio?", "A ratio compares two quantities. If there are 2 boys and 3 girls, the ratio of boys to girls is 2 : 3.", T("ratio-bar")),
    ("CLASS_6", "Solve x + 5 = 12", "To find x, subtract 5 from both sides: x = 12 - 5, so x = 7.", T("algebra-stepper")),
    ("CLASS_6", "What is an acute angle?", "An acute angle is smaller than 90 degrees, like the angle between the hands at 1 o'clock.", T("angle-explorer")),
    ("CLASS_6", "What is a line segment?", "A line segment is a straight path between two end points. Unlike a ray, it does not go on forever.", T("geometry-basics")),
    ("CLASS_6", "Find the mean of 2, 4, 6.", "Add them: 2 + 4 + 6 = 12. There are 3 numbers, so the mean is 12 ÷ 3 = 4.", T("statistics-lab")),
    ("CLASS_6", "What is the next term in 3, 7, 11?", "Each term increases by 4, so the next term is 15.", T("pattern")),
    ("CLASS_6", "Okay, I understand now.", "Wonderful! That means you've got it. Shall we move on to the next topic?", NONE),
    ("CLASS_6", "Can you repeat that?", "Sure. Note that we change sides when we move a number across the equals sign.", T("algebra-stepper", "")),
    # ---------------- Class 7 ----------------
    ("CLASS_7", "What is the sum of angles in a triangle?", "The three angles of any triangle always add up to 180 degrees.", T("triangle-angle-sum")),
    ("CLASS_7", "Find the third angle if two angles are 50 and 60.", "The angles add up to 180, so the third angle is 180 - 50 - 60 = 70 degrees.", T("triangle-angle-sum")),
    ("CLASS_7", "What is 2 to the power 5?", "2 to the power 5 means 2 multiplied by itself 5 times: 2 × 2 × 2 × 2 × 2 = 32.", T("concept-explorer")),
    ("CLASS_7", "What is simple interest on 1000 at 5% for 2 years?", "Simple interest is P × R × T ÷ 100 = 1000 × 5 × 2 ÷ 100 = 100 rupees.", T("concept-explorer", "percent-circle")),
    ("CLASS_7", "What is the area of a circle of radius 7?", "Area of a circle is pi r squared, so 22/7 × 7 × 7 = 154 square units.", T("circle")),
    ("CLASS_7", "A train covers 300 km in 5 hours. Find its speed.", "Speed is distance divided by time: 300 ÷ 5 = 60 km per hour.", T("concept-explorer")),
    ("CLASS_7", "If a shirt costs 400 and is sold for 500, what is the profit?", "Profit is selling price minus cost price: 500 - 400 = 100 rupees.", T("concept-explorer", "money")),
    ("CLASS_7", "What are corresponding angles?", "When a transversal cuts two parallel lines, corresponding angles are in matching positions and they are equal.", T("parallel-transversal")),
    ("CLASS_7", "In a right triangle the sides are 3 and 4. Find the hypotenuse.", "By Pythagoras, hypotenuse squared = 3² + 4² = 9 + 16 = 25, so the hypotenuse is 5.", T("pythagoras")),
    ("CLASS_7", "What is -4 × -3?", "A negative times a negative is positive, so -4 × -3 = 12.", T("integer-line")),
    # ---------------- Class 8 ----------------
    ("CLASS_8", "Yes?", "Alright, let's find the time. A car travels 120 kilometers at 40 kilometers per hour. How many hours does it take? Remember, time is distance divided by speed. Give it a try.", T("concept-explorer")),
    ("CLASS_8", "No, I said 60. You took 16.", "Oh, sorry! I misheard you. You said 60, and that is exactly right. 30 × 2 is indeed 60. Great job catching that. Ready to try a problem where we find the time instead?", T("concept-explorer", "")),
    ("CLASS_8", "If 5 pens cost 40 rupees, how much do 8 pens cost?", "One pen costs 40 ÷ 5 = 8 rupees, so 8 pens cost 8 × 8 = 64 rupees. This is direct proportion.", T("ratio-bar", "money", "concept-explorer")),
    ("CLASS_8", "6 workers finish a job in 10 days. How long will 12 workers take?", "More workers means fewer days, so this is inverse proportion. 6 × 10 = 60 worker-days, and 60 ÷ 12 = 5 days.", T("ratio-bar", "concept-explorer")),
    ("CLASS_8", "What is the compound interest on 10000 at 10% for 2 years?", "Amount = 10000 × (1.1)² = 12100, so the compound interest is 2100 rupees.", T("compound-interest-visual")),
    ("CLASS_8", "Is 1728 a perfect cube?", "Break 1728 into prime factors: 2 × 2 × 2 × 2 × 2 × 2 × 3 × 3 × 3. Each factor makes a group of three, so yes, 1728 = 12³.", T("factor-tree")),
    ("CLASS_8", "What is the square root of 144?", "144 = 12 × 12, so the square root of 144 is 12.", T("factor-tree")),
    ("CLASS_8", "What is the volume of a cube of side 3 cm?", "Volume of a cube is side cubed, so 3 × 3 × 3 = 27 cubic centimetres.", T("mensuration-cube")),
    ("CLASS_8", "Find the volume of a cylinder of radius 7 and height 10.", "Volume of a cylinder is pi r squared h = 22/7 × 49 × 10 = 1540 cubic units.", T("mensuration-cylinder")),
    ("CLASS_8", "What is (a+b)²?", "(a + b)² = a² + 2ab + b². The 2ab comes from the two rectangles of area a × b.", T("algebra-tiles")),
    ("CLASS_8", "Factorise x² + 5x + 6.", "Find two numbers that multiply to 6 and add to 5: 2 and 3. So x² + 5x + 6 = (x + 2)(x + 3).", T("factor-rectangle")),
    ("CLASS_8", "What are the properties of a parallelogram?", "In a parallelogram, opposite sides are equal and parallel, opposite angles are equal, and the diagonals bisect each other.", T("quadrilateral-morph")),
    ("CLASS_8", "What is 10 to the power 4 divided by 10 to the power 2?", "When dividing powers with the same base, subtract the exponents: 10 to the power 4 - 2 = 10 squared = 100.", T("concept-explorer")),
    ("CLASS_8", "What is 15% discount on 600?", "15% of 600 is 90, so the price after discount is 600 - 90 = 510 rupees.", T("percent-circle")),
    ("CLASS_8", "Plot (2, 3).", "Move 2 units along the x-axis and 3 units up the y-axis, and mark the point (2, 3).", T("coordinate", "linear-graph")),
    ("CLASS_8", "I don't know", "That's okay! Let's think together. What do we do first when we see brackets?", NONE),
    ("CLASS_8", "Great, thanks", "You're welcome! You've done well with proportional reasoning today. Note that practice makes it stick.", NONE),
    ("CLASS_8", "What is the area of a trapezium with parallel sides 6 and 10 and height 4?", "Area of a trapezium = ½ × (6 + 10) × 4 = 32 square units.", T("area-resizer")),
    # ---------------- Class 9 ----------------
    ("CLASS_9", "Is root 2 rational?", "No, √2 is irrational. Its decimal goes on forever without repeating.", T("number-line", "sqrt-number-line")),
    ("CLASS_9", "How do I show root 2 on the number line?", "Draw a right triangle with sides 1 and 1 on the number line. The hypotenuse is √2; swing it down with a compass to mark √2.", T("sqrt-number-line")),
    ("CLASS_9", "What is a polynomial?", "A polynomial is an expression like 3x² + 2x + 1 with whole-number powers of x.", T("factor-rectangle")),
    ("CLASS_9", "What is the remainder when x³ + 1 is divided by x + 1?", "By the remainder theorem, put x = -1: (-1)³ + 1 = 0, so the remainder is 0.", T("factor-rectangle")),
    ("CLASS_9", "Draw the graph of y = 2x + 1.", "Make a table: x = 0 gives y = 1, x = 1 gives y = 3. Plot these points and join them with a straight line.", T("linear-graph")),
    ("CLASS_9", "What is the probability of getting a head when a coin is tossed?", "A coin has 2 equally likely outcomes, head or tail, so the probability of a head is 1/2.", T("probability-coin")),
    ("CLASS_9", "Find the median of 3, 8, 5, 1, 9.", "Arrange in order: 1, 3, 5, 8, 9. The middle value is 5, so the median is 5.", T("statistics-lab")),
    ("CLASS_9", "What is the area of a triangle with base 10 and height 6?", "Area of a triangle is half × base × height = ½ × 10 × 6 = 30 square units.", T("area-resizer")),
    ("CLASS_9", "What is Heron's formula?", "Heron's formula gives the area of a triangle from its three sides: area = √(s(s−a)(s−b)(s−c)), where s is half the perimeter.", T("area-resizer", "triangle-explorer", "triangle-angle-sum")),
    ("CLASS_9", "What does an angle subtended by a chord mean?", "Equal chords of a circle subtend equal angles at the centre.", T("circle")),
    ("CLASS_9", "What is the surface area of a cuboid 4 × 3 × 2?", "Surface area = 2(lb + bh + hl) = 2(12 + 6 + 8) = 52 square units.", T("shape-lab", "mensuration-cube")),
    # ---------------- Class 10 ----------------
    ("CLASS_10", "Solve x² - 5x + 6 = 0.", "Factor it as (x - 2)(x - 3) = 0, so x = 2 or x = 3. These are the roots of the quadratic equation.", T("linear-graph", "factor-rectangle")),
    ("CLASS_10", "What is sin 30?", "sin 30° = 1/2. In a right triangle, sine is the opposite side divided by the hypotenuse.", T("trig-basic")),
    ("CLASS_10", "A tower casts a shadow; the angle of elevation of the sun is 45°. Find the height if the shadow is 20 m.", "tan 45° = height ÷ 20, and tan 45° = 1, so the height is 20 m.", T("heights-distances-scene")),
    ("CLASS_10", "Find the distance between (0, 0) and (3, 4).", "Distance = √((3-0)² + (4-0)²) = √25 = 5 units.", T("coordinate")),
    ("CLASS_10", "What is the nth term of 2, 5, 8?", "This is an AP with first term 2 and common difference 3, so the nth term is 2 + (n - 1) × 3 = 3n - 1.", T("pattern")),
    ("CLASS_10", "What is the probability of getting a 6 on a die?", "A die has 6 equally likely outcomes and only one is a 6, so the probability is 1/6.", T("probability-dice")),
    ("CLASS_10", "What is a tangent to a circle?", "A tangent touches the circle at exactly one point, called the point of contact, and it is perpendicular to the radius there.", T("circle-tangent")),
    ("CLASS_10", "Find the area of a sector of angle 60° in a circle of radius 6.", "Area of a sector = (60/360) × π × 6² = 6π square units.", T("circle")),
    ("CLASS_10", "Solve 2x + 3y = 12 and x - y = 1.", "From the second equation x = y + 1. Substitute: 2(y + 1) + 3y = 12, so y = 2 and x = 3. The two lines intersect at (3, 2).", T("line-intersection", "algebra-stepper", "linear-graph")),
    ("CLASS_10", "Find the HCF of 96 and 404 by prime factorisation.", "96 = 2⁵ × 3 and 404 = 2² × 101, so the HCF is 2² = 4.", T("factor-tree")),
    ("CLASS_10", "What is the curved surface area of a cone?", "The curved surface area of a cone is π r l, where l is the slant height.", T("mensuration-cylinder", "circle", "")),
    ("CLASS_10", "Let's stop here.", "Sure, good work today! You covered quadratic equations well. See you next time.", NONE),
]
