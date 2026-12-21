"""Shared affordance-typed semantic lexicon for synthetic task generators.

Every noun and entity pool is manually reviewed for semantic realism and organized
by physical/functional affordance so impossible pairings (e.g. liquids in tables,
beds stored in heads, bulky anchors in handheld small-object pools, or non-physical
codes picked up as cargo) cannot be generated:

  - `SMALL_OBJECTS_*`   : portable handheld countable objects (explicit singular/plural)
  - `LARGE_ITEMS_*`     : bulky physical inventory (planks, tents, anchors, etc.)
  - `TOOLS_*`           : handheld tools (no pair-only nouns like pliers/scissors)
  - `EQUIPMENT_*`       : heavy workshop equipment (anvils, vises, hoists, winches)
  - `CONTAINERS_IN_*`   : enclosing solid-object containers (excludes D105 'box')
  - `SURFACES_ON_*`     : flat supporting surfaces
  - `STANDS_RACKS_*`    : non-flat structural supports (easels, tripods, racks, trestles)
  - `FOODS_COUNTABLE_*` : whole countable food items
  - `MERCHANDISE_*`     : union of all concrete warehouse inventory pools above
  - `LIQUID_DOMAINS_*`  : domain-matched (vessels, liquids, mutually-exclusive colors)
  - `GASES_*`           : gaseous substances
  - `POWDERS_*`         : fine powdered substances
  - `GRANULARS_*`       : coarse granular materials
  - `WAREHOUSES_*`      : named branch/warehouse locations
  - `PEOPLE_*`          : reviewed human personal names (rich 1-tok Unigram coverage on both splits)
  - `BUILDINGS_ROOMS_*` : coherent building-specific locations `(action_id, display_label)`
  - `ACCESS_KEYS_*`     : collectible physical access credentials `(action_id, display_label)`
  - `CARGO_ITEMS_*`     : realistic courier cargo (excludes robot power terms like battery/cell)
  - `CRAFT_DOMAINS_*`   : coherent consumable-only assembly/cooking/packaging domains with alt paths
  - `FERRY_CONFLICTS_*` : realistic land food-chain triples & 4-item non-isomorphic conflict graphs
  - `FERRY_SAFE_CARGO_*`: compatible cargo sets for zero-conflict & 4-item ferry problems
  - `CAUSAL_MONOTONIC_*`: named positive-index scoring domains (clean single words)
  - `CAUSAL_BOOL_*`     : realistic monotone operational/event chains (used only with AND/OR)
  - `GRAPH_NODES_*`     : single-letter node/circuit labels (`A..M` excl. `I`; `N..Z` excl. `O`/`U`)

Disjointness contract:
  - Enforces strict whole-word, case-insensitive, and simple stem-variant disjointness across
    ALL rendered v2 entity categories (including building names, craft domain names, and display
    labels) between `TRAIN` and `HELD`.
  - Accidental English character substrings across unrelated words (e.g. `oats` in `coats`,
    `Vera` in `beverage`) are not prohibited; legacy `slm/tasks.py` retains its own historical
    short lists for D176 compatibility.
  - Pure stdlib, zero circular imports, deterministic tuple ordering (`PYTHONHASHSEED`-safe).
"""

_VOWEL_SOUND_EXCEPTIONS_AN = ("hour", "honest", "honor", "heir", "herb")
_VOWEL_SOUND_EXCEPTIONS_A = (
    "uniform", "unit", "union", "unique", "unicorn", "university", "unicycle",
    "user", "useful", "usual", "utensil", "ukulele", "europe", "one", "once",
)


def indef(phrase):
    """Return `a <phrase>` or `an <phrase>` with narrowed English phonetic exceptions."""
    p = phrase.strip()
    if not p:
        return p
    first = p.split()[0].lower()
    if any(first.startswith(x) for x in _VOWEL_SOUND_EXCEPTIONS_AN):
        return f"an {p}"
    if any(first.startswith(x) for x in _VOWEL_SOUND_EXCEPTIONS_A):
        return f"a {p}"
    art = "an" if first[0] in "aeiou" else "a"
    return f"{art} {p}"


a_an = indef


def cap_first(text):
    """Capitalize only the first character of a string without lowercasing proper names."""
    return text[0].upper() + text[1:] if text else text


# ---------------------------------------------------------------------------
# HELD pools
# ---------------------------------------------------------------------------

SMALL_OBJECTS_HE = (
    ("peg", "pegs"), ("coil", "coils"), ("scroll", "scrolls"), ("binder", "binders"),
    ("torch", "torches"), ("tassel", "tassels"), ("ledger", "ledgers"), ("stamp", "stamps"),
    ("buckle", "buckles"), ("bobbin", "bobbins"), ("pulley", "pulleys"), ("toggle", "toggles"),
    ("clamp", "clamps"), ("spindle", "spindles"), ("shuttle", "shuttles"), ("eyelet", "eyelets"),
    ("grommet", "grommets"), ("shim", "shims"), ("cleat", "cleats"), ("shackle", "shackles"),
    ("swivel", "swivels"), ("carabiner", "carabiners"), ("thimble", "thimbles"), ("quill", "quills"),
    ("inkwell", "inkwells"), ("blotter", "blotters"), ("stylus", "styluses"), ("chronometer", "chronometers"),
    ("sextant", "sextants"), ("astrolabe", "astrolabes"), ("cymbal", "cymbals"), ("chime", "chimes"),
    ("bugle", "bugles"), ("lyre", "lyres"), ("oboe", "oboes"), ("pestle", "pestles"),
    ("crucible", "crucibles"), ("pipette", "pipettes"), ("sconce", "sconces"), ("prism", "prisms"),
    ("abacus", "abacuses"), ("amulet", "amulets"), ("plumb", "plumbs"), ("loupe", "loupes"),
    ("lute", "lutes"), ("orb", "orbs"), ("chalice", "chalices"), ("locket", "lockets"),
)

LARGE_ITEMS_HE = (
    ("mast", "masts"), ("spar", "spars"), ("prow", "prows"), ("catwalk", "catwalks"),
)

TOOLS_HE = (
    ("chisel", "chisels"), ("mallet", "mallets"), ("trowel", "trowels"), ("awl", "awls"),
    ("rasp", "rasps"), ("gimlet", "gimlets"), ("mattock", "mattocks"), ("scythe", "scythes"),
    ("sickle", "sickles"), ("adze", "adzes"),
)

EQUIPMENT_HE = (
    ("brazier", "braziers"), ("lathe", "lathes"), ("press", "presses"), ("capstan", "capstans"),
)

CONTAINERS_IN_HE = (
    ("hamper", "hampers"), ("satchel", "satchels"), ("coffer", "coffers"), ("valise", "valises"),
    ("duffel", "duffels"), ("pannier", "panniers"), ("canister", "canisters"), ("cask", "casks"),
)

SURFACES_ON_HE = (
    ("tray", "trays"), ("plinth", "plinths"), ("console", "consoles"),
    ("credenza", "credenzas"), ("dais", "daises"),
)

STANDS_RACKS_HE = (
    ("trestle", "trestles"), ("lectern", "lecterns"), ("gantry", "gantries"),
)

FOODS_COUNTABLE_HE = (
    ("quince", "quinces"), ("persimmon", "persimmons"), ("pomegranate", "pomegranates"),
    ("chestnut", "chestnuts"), ("macadamia", "macadamias"), ("parsnip", "parsnips"),
    ("artichoke", "artichokes"), ("scone", "scones"), ("croissant", "croissants"), ("strudel", "strudels"),
)

MERCHANDISE_HE = (
    SMALL_OBJECTS_HE + LARGE_ITEMS_HE + TOOLS_HE + EQUIPMENT_HE
    + CONTAINERS_IN_HE + SURFACES_ON_HE + STANDS_RACKS_HE + FOODS_COUNTABLE_HE
)

LIQUID_DOMAINS_HE = (
    {
        "name": "held_beverage",
        "colors": ("amber", "ivory", "cobalt", "teal", "indigo", "ochre"),
        "vessels": ("decanter", "flagon", "tankard", "goblet"),
        "liquids": ("nectar", "cordial", "syrup", "espresso", "chai"),
    },
    {
        "name": "held_lab",
        "colors": ("amber", "ivory", "cobalt", "teal", "indigo", "ochre"),
        "vessels": ("flask", "vial", "phial"),
        "liquids": ("brine", "reagent", "solute", "serum", "infusion"),
    },
)

GASES_HE = ("krypton", "xenon", "butane", "ammonia")
POWDERS_HE = ("borax", "gypsum", "talc")
GRANULARS_HE = ("pumice", "silica", "shale")

WAREHOUSES_HE = (
    "Spruce", "Willow", "Aspen", "Larch", "Poplar", "Cypress", "Linden", "Walnut",
    "Summit", "Valley", "Harbor", "Canyon", "Meadow", "Knoll", "Basin", "Grove",
    "Tundra", "Steppe", "Lagoon", "Fjord", "Atoll", "Plateau", "Ravine", "Estuary",
)

# 66 reviewed held human names (40+ single-token capitalized Unigram-24k names; zero nickname overlap with TR!)
PEOPLE_HE = (
    "Quinn", "Sam", "Tara", "Vera", "Wade", "Xena",
    "Yuri", "Zara", "Bram", "Cora", "Dax", "Faye", "Gale", "Hugo",
    "Ines", "Jude", "Lyle", "Mireille", "Nils", "Orla", "Pietro",
    "Boone", "Celine", "Dario", "Esme", "Farah", "Gideon", "Hana",
    "Agnes", "Annie", "Barbara", "Betty", "Cindy", "Courtney", "Dorothy",
    "Elaine", "Eleanor", "Kara", "Kelsey", "Lorraine", "Marjorie",
    "Miranda", "Nancy", "Susie", "Billy", "Brett", "Chuck", "Cyrus",
    "Dave", "Eddie", "Edwin", "Floyd", "Gene", "Glenn",
    "Hank", "Hans", "Hugh", "Jasper", "Joey", "Kirk", "Levi",
    "Lloyd", "Luther", "Milo", "Quincy", "Stefan",
)

# Coherent building-specific indoor locations: (building_label, ((action_id, display_label), ...))
BUILDINGS_ROOMS_HE = (
    ("observatory", (
        ("atrium", "the atrium"),
        ("rotunda", "the rotunda"),
        ("dome", "the observatory dome"),
        ("telemetry", "the telemetry bay"),
        ("optics", "the optics chamber"),
        ("meridian", "the meridian bay"),
    )),
    ("tribunal", (
        ("vestibule", "the vestibule"),
        ("chamber", "the judge chamber"),
        ("vesting", "the vesting chamber"),
        ("clerk", "the clerk alcove"),
        ("annex", "the filing annex"),
        ("cellar", "the cellar"),
    )),
    ("transit depot", (
        ("concourse", "the concourse"),
        ("farebooth", "the fare booth"),
        ("boardingbay", "the boarding bay"),
        ("baggagebay", "the baggage bay"),
        ("signalbay", "the signal bay"),
        ("alcove", "the service alcove"),
    )),
)

# Collectible physical access credentials ONLY: (action_id, display_label)
ACCESS_KEYS_HE = (
    ("dongle", "the pewter dongle"),
    ("signet", "the bronze signet"),
    ("medallion", "the cobalt medallion"),
    ("wristband", "the teal wristband"),
    ("lanyard", "the indigo lanyard"),
    ("transponder", "the gate transponder"),
)

CARGO_ITEMS_HE = ("capsule", "relic", "module", "canister", "artifact", "probe", "satchel", "beacon")

# Coherent, physically sensible consumable-only crafting domains with alternative recipe paths!
# Tuple: (domain_label, base_items, recipes[(in1, in2, out), ...])
CRAFT_DOMAINS_HE = (
    (
        "apothecary",
        ("beeswax", "wick", "tallow", "lye", "sage", "kaolin"),
        (
            ("beeswax", "wick", "wax taper"),
            ("wax taper", "beeswax", "tall pillar"),
            ("tallow", "lye", "plain soap"),
            ("plain soap", "sage", "herbal soap"),
            ("plain soap", "kaolin", "kaolin soap"),
            ("beeswax", "sage", "herbal balm"),
            ("tall pillar", "herbal balm", "apothecary hamper"),
            ("herbal soap", "herbal balm", "apothecary hamper"),
            ("wax taper", "herbal soap", "bath hamper"),
        ),
    ),
    (
        "goldsmith",
        ("platinum", "clasp", "braid", "opal", "pearl", "bezel"),
        (
            ("platinum", "bezel", "filigree"),
            ("filigree", "opal", "opal pendant"),
            ("filigree", "pearl", "pearl pendant"),
            ("braid", "clasp", "braided strand"),
            ("braided strand", "opal pendant", "opal choker"),
            ("braided strand", "pearl pendant", "pearl choker"),
            ("opal choker", "pearl", "jeweled tiara"),
            ("pearl choker", "opal", "jeweled tiara"),
        ),
    ),
    (
        "bindery",
        ("parchment", "twine", "paste", "vellum", "pigment", "gilt"),
        (
            ("parchment", "twine", "sewn folio"),
            ("vellum", "paste", "vellum cover"),
            ("sewn folio", "vellum cover", "plain codex"),
            ("pigment", "gilt", "gilded lacquer"),
            ("plain codex", "gilded lacquer", "gilded codex"),
            ("parchment", "pigment", "tinted folio"),
            ("tinted folio", "vellum cover", "gilded codex"),
            ("vellum", "gilt", "embossed cover"),
        ),
    ),
)

# Realistic land food-chain conflicts + non-isomorphic 4-item conflict topologies
FERRY_CONFLICTS_HE = (
    # 3-item classic chain (0-1, 1-2)
    (("a hound", "a hare", "a hamper of clover"), (
        (0, 1, "the hound will chase the hare"),
        (1, 2, "the hare will eat the clover"),
    )),
    (("a weasel", "a quail", "a satchel of oats"), (
        (0, 1, "the weasel will eat the quail"),
        (1, 2, "the quail will eat the oats"),
    )),
    (("a bobcat", "a lamb", "a truss of alfalfa"), (
        (0, 1, "the bobcat will attack the lamb"),
        (1, 2, "the lamb will eat the alfalfa"),
    )),
    (("a jackal", "a kid", "a truss of rye"), (
        (0, 1, "the jackal will attack the kid"),
        (1, 2, "the kid will eat the rye"),
    )),
)

# Non-isomorphic 4-item conflict graphs for HELD (disjoint pairs vs star vs 3-edge chain)
FERRY_4ITEM_HE = (
    # Disjoint 2-edge pair: (0-1) and (2-3)
    (("a hound", "a hare", "a weasel", "a quail"), (
        (0, 1, "the hound will chase the hare"),
        (2, 3, "the weasel will eat the quail"),
    )),
    # 3-edge chain: 0-1, 1-2, 2-3
    (("a bobcat", "a weasel", "a quail", "a satchel of oats"), (
        (0, 1, "the bobcat will attack the weasel"),
        (1, 2, "the weasel will eat the quail"),
        (2, 3, "the quail will eat the oats"),
    )),
    # Star: 0 conflicts with 1, 2, and 3
    (("a jackal", "a hare", "a quail", "a lamb"), (
        (0, 1, "the jackal will chase the hare"),
        (0, 2, "the jackal will eat the quail"),
        (0, 3, "the jackal will attack the lamb"),
    )),
)

FERRY_SAFE_CARGO_HE = (
    ("an amber decanter", "a pewter goblet", "an indigo tray", "a parchment scroll"),
    ("a bronze sextant", "a carved mallet", "an ivory bobbin", "a cobalt pulley"),
)

# Exclude 'O' (looks like 0) and 'U' (counterfactual hidden noise symbol)
GRAPH_NODES_HE = ("N", "P", "Q", "R", "S", "T", "V", "W", "X", "Y", "Z")

# Clean English single-word positive-index domains (zero overlap with courier action 'charge')
CAUSAL_MONOTONIC_HE = (
    ("breeze", "swell", "spray", "erosion", "upkeep"),
    ("radiance", "solar", "storage", "reserve", "uptime"),
)

# Monotone Boolean operational/event chains (used strictly with monotone AND/OR gates!)
CAUSAL_BOOL_HE = (
    ("gale", "swell", "warning", "siren", "closure"),
    ("tremor", "cracking", "klaxon", "evacuation", "inspection"),
)


# ---------------------------------------------------------------------------
# TRAIN pools
# ---------------------------------------------------------------------------

SMALL_OBJECTS_TR = (
    # Stationery & books
    ("pen", "pens"), ("pencil", "pencils"), ("marker", "markers"), ("crayon", "crayons"),
    ("eraser", "erasers"), ("ruler", "rulers"), ("notebook", "notebooks"), ("folder", "folders"),
    ("envelope", "envelopes"), ("postcard", "postcards"), ("sticker", "stickers"), ("label", "labels"),
    ("bookmark", "bookmarks"), ("notepad", "notepads"), ("sketchbook", "sketchbooks"), ("journal", "journals"),
    ("calendar", "calendars"), ("book", "books"), ("novel", "novels"), ("manual", "manuals"),
    ("comic", "comics"), ("leaflet", "leaflets"), ("brochure", "brochures"), ("ticket", "tickets"),
    ("coupon", "coupons"), ("chart", "charts"), ("map", "maps"), ("poster", "posters"),
    ("painting", "paintings"), ("sketch", "sketches"), ("frame", "frames"), ("mirror", "mirrors"),
    # Hardware & small fasteners
    ("bolt", "bolts"), ("nail", "nails"), ("screw", "screws"), ("washer", "washers"),
    ("rivet", "rivets"), ("dowel", "dowels"), ("wedge", "wedges"), ("hinge", "hinges"),
    ("latch", "latches"), ("padlock", "padlocks"), ("key", "keys"), ("hook", "hooks"),
    ("knob", "knobs"), ("dial", "dials"), ("switch", "switches"), ("plug", "plugs"),
    ("fuse", "fuses"), ("sensor", "sensors"), ("magnet", "magnets"), ("gear", "gears"),
    ("spring", "springs"), ("valve", "valves"), ("nozzle", "nozzles"), ("gasket", "gaskets"),
    ("bracket", "brackets"), ("collar", "collars"), ("flange", "flanges"), ("pin", "pins"),
    ("clip", "clips"), ("button", "buttons"), ("zipper", "zippers"), ("ribbon", "ribbons"),
    ("patch", "patches"), ("badge", "badges"), ("emblem", "emblems"), ("wheel", "wheels"),
    ("pipe", "pipes"), ("wire", "wires"), ("rod", "rods"), ("tile", "tiles"),
    ("brick", "bricks"), ("block", "blocks"), ("panel", "panels"), ("pane", "panes"),
    # Kitchen & tableware
    ("mug", "mugs"), ("cup", "cups"), ("bowl", "bowls"), ("plate", "plates"),
    ("saucer", "saucers"), ("platter", "platters"), ("dish", "dishes"), ("spoon", "spoons"),
    ("fork", "forks"), ("ladle", "ladles"), ("whisk", "whisks"), ("spatula", "spatulas"),
    ("funnel", "funnels"), ("strainer", "strainers"), ("grater", "graters"),
    ("napkin", "napkins"), ("coaster", "coasters"), ("candle", "candles"), ("teaspoon", "teaspoons"),
    ("kettle", "kettles"), ("skillet", "skillets"), ("teapot", "teapots"), ("lid", "lids"),
    ("cork", "corks"), ("stopper", "stoppers"), ("jar", "jars"), ("jug", "jugs"),
    ("bottle", "bottles"), ("pitcher", "pitchers"), ("carafe", "carafes"), ("pot", "pots"),
    ("pan", "pans"), ("sieve", "sieves"), ("straw", "straws"),
    # Personal, household, apparel & craft items
    ("coin", "coins"), ("medal", "medals"), ("ring", "rings"), ("brooch", "brooches"),
    ("bracelet", "bracelets"), ("necklace", "necklaces"), ("watch", "watches"), ("clock", "clocks"),
    ("compass", "compasses"), ("whistle", "whistles"), ("bell", "bells"), ("lantern", "lanterns"),
    ("flashlight", "flashlights"), ("bulb", "bulbs"), ("comb", "combs"), ("brush", "brushes"),
    ("sponge", "sponges"), ("towel", "towels"), ("apron", "aprons"), ("glove", "gloves"),
    ("mitten", "mittens"), ("sock", "socks"), ("hat", "hats"), ("cap", "caps"),
    ("scarf", "scarves"), ("belt", "belts"), ("wallet", "wallets"), ("purse", "purses"),
    ("umbrella", "umbrellas"), ("toy", "toys"), ("marble", "marbles"), ("kite", "kites"),
    ("balloon", "balloons"), ("puppet", "puppets"), ("doll", "dolls"), ("figurine", "figurines"),
    ("ornament", "ornaments"), ("pebble", "pebbles"), ("shell", "shells"), ("acorn", "acorns"),
    ("pinecone", "pinecones"), ("seed", "seeds"), ("feather", "feathers"), ("bead", "beads"),
    ("gem", "gems"), ("crystal", "crystals"), ("lens", "lenses"), ("filter", "filters"),
    ("radio", "radios"), ("speaker", "speakers"), ("charger", "chargers"), ("adapter", "adapters"),
    ("cord", "cords"), ("rope", "ropes"), ("strap", "straps"), ("chain", "chains"),
    ("buoy", "buoys"), ("paddle", "paddles"), ("helmet", "helmets"), ("boot", "boots"),
    ("shoe", "shoes"), ("sandal", "sandals"), ("coat", "coats"), ("jacket", "jackets"),
    ("sweater", "sweaters"), ("shirt", "shirts"), ("blanket", "blankets"), ("pillow", "pillows"),
    ("cushion", "cushions"), ("rug", "rugs"), ("curtain", "curtains"), ("sheet", "sheets"),
    ("quilt", "quilts"), ("flag", "flags"), ("banner", "banners"), ("vase", "vases"),
    ("planter", "planters"), ("hourglass", "hourglasses"),
    # Instruments & measuring devices
    ("flute", "flutes"), ("drum", "drums"), ("violin", "violins"), ("trumpet", "trumpets"),
    ("guitar", "guitars"), ("horn", "horns"), ("harmonica", "harmonicas"), ("saxophone", "saxophones"),
    ("camera", "cameras"), ("telescope", "telescopes"), ("microscope", "microscopes"), ("thermometer", "thermometers"),
    ("barometer", "barometers"), ("timer", "timers"), ("meter", "meters"), ("scale", "scales"),
    ("spool", "spools"), ("packet", "packets"), ("tarp", "tarps"), ("canteen", "canteens"),
    ("flare", "flares"), ("skate", "skates"), ("ball", "balls"), ("bat", "bats"),
    ("racquet", "racquets"), ("net", "nets"), ("cone", "cones"), ("hoop", "hoops"),
    ("candleholder", "candleholders"),
)

LARGE_ITEMS_TR = (
    ("plank", "planks"), ("board", "boards"), ("beam", "beams"), ("pole", "poles"),
    ("stake", "stakes"), ("post", "posts"), ("rail", "rails"), ("anchor", "anchors"),
    ("oar", "oars"), ("tent", "tents"), ("cot", "cots"), ("sled", "sleds"),
)

TOOLS_TR = (
    ("hammer", "hammers"), ("wrench", "wrenches"), ("saw", "saws"), ("drill", "drills"),
    ("screwdriver", "screwdrivers"), ("shovel", "shovels"), ("rake", "rakes"), ("hoe", "hoes"),
    ("spade", "spades"), ("broom", "brooms"), ("mop", "mops"), ("scraper", "scrapers"),
    ("roller", "rollers"), ("paintbrush", "paintbrushes"), ("crowbar", "crowbars"), ("hatchet", "hatchets"),
    ("axe", "axes"), ("pickaxe", "pickaxes"), ("sledgehammer", "sledgehammers"), ("plane", "planes"),
    ("auger", "augers"), ("reamer", "reamers"), ("spanner", "spanners"), ("ratchet", "ratchets"),
    ("socket", "sockets"), ("blade", "blades"), ("knife", "knives"), ("cleaver", "cleavers"),
    ("peeler", "peelers"), ("corer", "corers"), ("opener", "openers"), ("corkscrew", "corkscrews"),
    ("dustpan", "dustpans"), ("squeegee", "squeegees"), ("plunger", "plungers"), ("pump", "pumps"),
    ("jack", "jacks"),
)

EQUIPMENT_TR = (
    ("vise", "vises"), ("anvil", "anvils"), ("winch", "winches"), ("hoist", "hoists"),
)

CONTAINERS_IN_TR = (
    ("crate", "crates"), ("basket", "baskets"), ("bin", "bins"), ("barrel", "barrels"),
    ("bucket", "buckets"), ("pail", "pails"), ("tub", "tubs"), ("tote", "totes"),
    ("chest", "chests"), ("trunk", "trunks"), ("case", "cases"), ("carton", "cartons"),
    ("sack", "sacks"), ("bag", "bags"), ("pouch", "pouches"), ("pack", "packs"),
    ("backpack", "backpacks"), ("suitcase", "suitcases"), ("briefcase", "briefcases"), ("drawer", "drawers"),
    ("cabinet", "cabinets"), ("locker", "lockers"), ("cupboard", "cupboards"), ("wardrobe", "wardrobes"),
    ("cooler", "coolers"), ("tin", "tins"), ("can", "cans"), ("tube", "tubes"),
    ("urn", "urns"), ("keg", "kegs"), ("vat", "vats"), ("tank", "tanks"),
)

SURFACES_ON_TR = (
    ("table", "tables"), ("desk", "desks"), ("shelf", "shelves"), ("counter", "counters"),
    ("bench", "benches"), ("stool", "stools"), ("chair", "chairs"), ("ledge", "ledges"),
    ("mantel", "mantels"), ("pedestal", "pedestals"), ("pallet", "pallets"), ("cart", "carts"),
    ("wagon", "wagons"), ("workbench", "workbenches"),
)

STANDS_RACKS_TR = (
    ("stand", "stands"), ("easel", "easels"), ("tripod", "tripods"), ("rack", "racks"),
)

FOODS_COUNTABLE_TR = (
    ("apple", "apples"), ("pear", "pears"), ("plum", "plums"), ("peach", "peaches"),
    ("lemon", "lemons"), ("lime", "limes"), ("orange", "oranges"), ("melon", "melons"),
    ("grape", "grapes"), ("cherry", "cherries"), ("fig", "figs"), ("olive", "olives"),
    ("mango", "mangoes"), ("banana", "bananas"), ("apricot", "apricots"), ("berry", "berries"),
    ("carrot", "carrots"), ("onion", "onions"), ("pepper", "peppers"), ("radish", "radishes"),
    ("turnip", "turnips"), ("beet", "beets"), ("potato", "potatoes"), ("tomato", "tomatoes"),
    ("cucumber", "cucumbers"), ("pumpkin", "pumpkins"), ("bean", "beans"), ("pea", "peas"),
    ("nut", "nuts"), ("almond", "almonds"), ("peanut", "peanuts"), ("loaf", "loaves"),
    ("roll", "rolls"), ("bun", "buns"), ("muffin", "muffins"), ("bagel", "bagels"),
    ("biscuit", "biscuits"), ("cookie", "cookies"), ("cracker", "crackers"), ("pretzel", "pretzels"),
    ("donut", "donuts"), ("waffle", "waffles"), ("pancake", "pancakes"), ("cake", "cakes"),
    ("pie", "pies"), ("tart", "tarts"), ("egg", "eggs"),
)

MERCHANDISE_TR = (
    SMALL_OBJECTS_TR + LARGE_ITEMS_TR + TOOLS_TR + EQUIPMENT_TR
    + CONTAINERS_IN_TR + SURFACES_ON_TR + STANDS_RACKS_TR + FOODS_COUNTABLE_TR
)

LIQUID_DOMAINS_TR = (
    {
        "name": "kitchen_pitchers",
        "colors": ("red", "blue", "green", "yellow", "white", "black", "orange", "purple"),
        "vessels": ("pitcher", "jug", "carafe", "bottle"),
        "liquids": ("water", "juice", "tea", "milk", "cider", "lemonade", "coffee", "cocoa", "soda", "punch"),
    },
    {
        "name": "kitchen_cups",
        "colors": ("red", "blue", "green", "yellow", "white", "black", "orange", "purple"),
        "vessels": ("cup", "mug", "tumbler", "jar"),
        "liquids": ("water", "juice", "tea", "milk", "cider", "lemonade", "coffee", "cocoa", "kefir", "buttermilk"),
    },
    {
        "name": "lab_beakers",
        "colors": ("red", "blue", "green", "yellow", "white", "black", "orange", "purple"),
        "vessels": ("beaker", "cylinder", "carboy", "bottle"),
        "liquids": ("saline", "ethanol", "acetone", "glycerin", "vinegar", "oil", "alcohol", "buffer"),
    },
)

GASES_TR = ("oxygen", "nitrogen", "helium", "argon", "steam", "propane", "methane", "hydrogen", "neon", "ozone")
POWDERS_TR = ("flour", "sugar", "salt", "cocoa", "starch", "sawdust", "cinnamon")
GRANULARS_TR = ("sand", "gravel", "mulch")

WAREHOUSES_TR = (
    "Oak", "Pine", "Cedar", "Birch", "Maple", "Alder", "Rowan", "Hazel",
    "Elm", "Ash", "Beech", "Sequoia", "Redwood", "Sycamore", "Juniper", "Hemlock",
    "Hickory", "Dogwood", "Magnolia", "Acacia", "Banyan", "Teak", "Balsa",
    "North", "South", "East", "West", "Midtown", "Uptown", "Downtown", "Westside",
    "Eastside", "Northside", "Southside", "Lakeside", "Hillside", "Riverside", "Brookside", "Parkside",
    "Bayside", "Creekside", "Sunnyside", "Woodside", "Cliffside", "Northgate", "Southgate", "Eastgate",
    "Westgate", "Highfield", "Greenfield", "Millbrook", "Clearbrook", "Stonebridge", "Fairview", "Clearview",
    "Fairway", "Maplewood", "Ashwood", "Elmwood", "Rosewood", "Ironwood", "Silverlake", "Goldcrest",
    "Pinecrest", "Redrock", "Whiteoak", "Greenhill", "Bluebell", "Hawthorne", "Foxglove", "Riverbend",
    "Bridgeport", "Portside", "Bayview", "Crestview", "Hillcrest", "Lakeview", "Parkview", "Brookhaven",
    "Woodhaven", "Fairhaven", "Newhaven", "Springdale", "Riverdale", "Hilldale", "Oakdale", "Pinedale",
    "Mapledale", "Ferndale", "Glendale", "Briarwood", "Driftwood", "Kingswood", "Westwood", "Eastwood",
    "Northwood", "Southwood", "Glenwood", "Edgewood", "Brentwood", "Lakewood", "Parkwood", "Rockwood",
    "Stonegate", "Bridgewater", "Clearwater", "Stillwater", "Coldwater", "Sweetwater", "Blackwater", "Suncrest",
    "Windward", "Leeward", "Kestrel", "Larkspur", "Alderbrook", "Cedarvale", "Pinehaven", "Oakmont",
)

# 500+ reviewed, real, diverse human personal names (zero overlap with PEOPLE_HE)
PEOPLE_TR = (
    "Aaron", "Abigail", "Adam", "Adele", "Adrian", "Aiden", "Aisha", "Alan",
    "Albert", "Alex", "Alexa", "Alice", "Alicia", "Alistair", "Alma", "Alvin",
    "Amanda", "Amelia", "Amir", "Amy", "Ananya", "Andrea", "Andrew",
    "Angela", "Anita", "Anna", "Anne", "Anthony", "Anya", "Arjun", "Arthur",
    "Asha", "Ashley", "Astrid", "Audrey", "Austin", "Ava", "Beatrice", "Ben",
    "Benjamin", "Beth", "Bianca", "Blake", "Bob", "Brenda", "Brian", "Bridget",
    "Brooke", "Bruce", "Bruno", "Bryan", "Caleb", "Calvin", "Camila", "Carl",
    "Carla", "Carlos", "Carmen", "Carol", "Caroline", "Carter", "Catherine", "Cecilia",
    "Charles", "Charlotte", "Chloe", "Chris", "Christian", "Christina", "Claire", "Clara",
    "Clark", "Claudia", "Colin", "Connor", "Craig", "Cynthia", "Daisy", "Damian",
    "Dan", "Daniel", "Daniela", "Daphne", "David", "Dean", "Deborah", "Declan",
    "Delia", "Dennis", "Derek", "Dev", "Diana", "Diego", "Dominic", "Donna",
    "Dora", "Doris", "Douglas", "Dylan", "Edgar", "Edith", "Edward", "Eileen",
    "Elena", "Eli", "Elias", "Elijah", "Elisa", "Eliza", "Elizabeth", "Ella",
    "Ellen", "Elliot", "Elsa", "Emilia", "Emily", "Emma", "Emmett", "Eric",
    "Erica", "Erik", "Erin", "Esther", "Ethan", "Eva", "Evan", "Evelyn",
    "Ezra", "Faith", "Fatima", "Felix", "Fiona", "Flora", "Florence", "Frances",
    "Francis", "Frank", "Fred", "Freya", "Gabriel", "Gabriela", "Garrett", "Gary",
    "Gavin", "Gemma", "George", "Georgia", "Gerald", "Gia", "Gina", "Gloria",
    "Gordon", "Grace", "Graham", "Grant", "Greg", "Greta", "Gwen", "Hailey",
    "Hannah", "Harold", "Harriet", "Harry", "Harvey", "Hassan", "Hazel", "Heather",
    "Hector", "Heidi", "Helen", "Helena", "Henry", "Holly", "Howard", "Ian",
    "Ibrahim", "Ida", "Imani", "Ingrid", "Irene", "Iris", "Isaac", "Isabel",
    "Isabella", "Isaiah", "Ivan", "Ivy", "Jack", "Jacob", "Jade", "Jake",
    "James", "Jamie", "Jane", "Janet", "Jared", "Jasmine", "Jason", "Javier",
    "Jay", "Jean", "Jeff", "Jenna", "Jennifer", "Jenny", "Jeremy", "Jerry",
    "Jesse", "Jessica", "Jill", "Jim", "Joan", "Joanna", "Joel", "John",
    "Jonah", "Jonathan", "Jordan", "Jorge", "Jose", "Joseph", "Josh", "Joshua",
    "Joy", "Joyce", "Juan", "Judith", "Judy", "Julia", "Julian", "Julie",
    "June", "Justin", "Kai", "Kamala", "Karen", "Karim", "Karina", "Karl",
    "Kate", "Katherine", "Kathleen", "Katie", "Kayla", "Keith", "Kelly", "Ken",
    "Kendra", "Kenneth", "Kevin", "Kim", "Kimberly", "Kiran", "Kristen", "Kurt",
    "Kyle", "Laila", "Lana", "Lance", "Lara", "Larry", "Laura", "Lauren",
    "Lawrence", "Layla", "Leah", "Leila", "Lena", "Leo", "Leon", "Leonard",
    "Leslie", "Lewis", "Liam", "Lidia", "Lila", "Lillian", "Lily", "Lin",
    "Lina", "Lincoln", "Linda", "Lindsay", "Lisa", "Logan", "Lois", "Lola",
    "Louisa", "Louise", "Lucas", "Lucia", "Lucille", "Lucy", "Luis", "Luke",
    "Lydia", "Lynn", "Mabel", "Madeleine", "Madeline", "Madison", "Mae", "Maggie",
    "Malik", "Mallory", "Mandy", "Manuel", "Marc", "Marco", "Marcus", "Margaret",
    "Margot", "Maria", "Marian", "Marie", "Marina", "Mario", "Marion", "Marissa",
    "Mark", "Martha", "Martin", "Martina", "Marvin", "Mary", "Mason", "Mateo",
    "Matilda", "Matthew", "Maureen", "Maurice", "Max", "Maya", "Megan", "Mei",
    "Melanie", "Melissa", "Melody", "Meredith", "Mia", "Micah", "Michael", "Michelle",
    "Miguel", "Mika", "Mike", "Mila", "Miles", "Mina", "Miriam", "Molly",
    "Mona", "Monica", "Morgan", "Morris", "Nadia", "Nadine", "Naomi", "Natalie",
    "Natasha", "Nathan", "Neal", "Neil", "Nell", "Nelson", "Nia", "Nicholas",
    "Nick", "Nicole", "Nikita", "Nina", "Noah", "Noel", "Noelle", "Nolan",
    "Nora", "Norman", "Noor", "Olga", "Olive", "Oliver", "Olivia",
    "Omar", "Oscar", "Otis", "Owen", "Paige", "Pamela", "Patricia",
    "Patrick", "Paul", "Paula", "Pauline", "Pedro", "Peggy", "Penelope", "Penny",
    "Percy", "Perry", "Peter", "Petra", "Philip", "Phoebe", "Phyllis", "Polly",
    "Priya", "Rachel", "Rafael", "Rahul", "Ralph", "Ramon", "Randall", "Randy",
    "Rani", "Raphael", "Raquel", "Ravi", "Ray", "Raymond", "Rebecca", "Regina",
    "Renee", "Reuben", "Rex", "Rhoda", "Richard", "Rita", "Robert", "Robin",
    "Rocco", "Rodney", "Roger", "Rohan", "Roland", "Roman", "Ronald", "Rory",
    "Rosalie", "Rose", "Rosemary", "Ross", "Rowan", "Roxanne", "Roy", "Ruben",
    "Ruby", "Rudy", "Russell", "Ruth", "Ryan", "Sabrina", "Sadie", "Sally",
    "Salma", "Sana", "Sandra", "Sanjay", "Sara", "Sarah", "Sasha", "Saul",
    "Savannah", "Scott", "Sean", "Sebastian", "Selena", "Serena", "Seth", "Shane",
    "Shannon", "Sharon", "Shaun", "Sheila", "Shelby", "Shirley", "Sidney", "Sienna",
    "Silas", "Simon", "Simone", "Sofia", "Sonia", "Sonya", "Sophia", "Sophie",
    "Spencer", "Stacey", "Stanley", "Stella", "Stephanie", "Stephen", "Steve", "Steven",
    "Stewart", "Stuart", "Sue", "Summer", "Susan", "Susanna", "Suzanne", "Sybil",
    "Syd", "Sydney", "Sylvia", "Tabitha", "Talia", "Tamara", "Tanya", "Tariq",
    "Tasha", "Taylor", "Ted", "Teresa", "Terrence", "Terry", "Tessa", "Theo",
    "Theodore", "Theresa", "Thomas", "Tiffany", "Tim", "Timothy", "Tina", "Toby",
    "Todd", "Tom", "Tomas", "Tony", "Tonya", "Tracey", "Tracy", "Travis",
    "Trevor", "Tricia", "Tristan", "Troy", "Tyler", "Uma", "Ursula", "Valerie",
    "Vanessa", "Victor", "Victoria", "Vijay", "Vikram", "Vincent", "Viola", "Violet",
    "Virginia", "Vivian", "Walter", "Wanda", "Warren", "Wayne", "Wendy", "Wesley",
    "Whitney", "Wilbur", "William", "Willis", "Wilma", "Wilson", "Winnie", "Winston",
    "Wyatt", "Yasmin", "Yolanda", "Yusuf", "Zachary", "Zane", "Zelda", "Zoe",
)

BUILDINGS_ROOMS_TR = (
    ("office building", (
        ("lobby", "the lobby"),
        ("foyer", "the front foyer"),
        ("mailroom", "the mailroom"),
        ("office", "the main office"),
        ("suite", "the corner suite"),
        ("lounge", "the break lounge"),
        ("archive", "the archive room"),
        ("copyroom", "the copy room"),
    )),
    ("laboratory", (
        ("airlock", "the airlock"),
        ("lab", "the main lab"),
        ("cleanroom", "the cleanroom"),
        ("storeroom", "the storeroom"),
        ("control", "the control hub"),
        ("vault", "the sample vault"),
        ("testlab", "the testing lab"),
        ("workshop", "the workshop"),
    )),
    ("clinic", (
        ("entry", "the clinic entry"),
        ("triage", "the triage room"),
        ("ward", "the patient ward"),
        ("pharmacy", "the pharmacy"),
        ("records", "the records room"),
        ("supply", "the supply room"),
        ("exam", "the exam room"),
        ("nursestation", "the nurse station"),
    )),
    ("warehouse", (
        ("loadingdock", "the loading dock"),
        ("sortingroom", "the sorting room"),
        ("packingroom", "the packing room"),
        ("coldroom", "the cold room"),
        ("dispatch", "the dispatch desk"),
        ("stockroom", "the stockroom"),
        ("toolroom", "the tool room"),
        ("breakroom", "the break room"),
    )),
    ("hotel", (
        ("hall", "the main hall"),
        ("parlor", "the parlor"),
        ("pantry", "the pantry"),
        ("kitchen", "the kitchen"),
        ("laundry", "the laundry room"),
        ("den", "the sitting den"),
        ("study", "the quiet study"),
        ("ballroom", "the ballroom"),
    )),
    ("museum", (
        ("gallery", "the main gallery"),
        ("hallway", "the central hallway"),
        ("readingroom", "the reading room"),
        ("catalogroom", "the catalog room"),
        ("restoreroom", "the restoration room"),
        ("displayhall", "the display hall"),
        ("curatorsuite", "the curator suite"),
        ("artvault", "the art vault"),
    )),
    ("school", (
        ("gym", "the gymnasium"),
        ("library", "the library"),
        ("studio", "the art studio"),
        ("classroom", "the classroom"),
        ("cafeteria", "the cafeteria"),
        ("lockers", "the locker room"),
        ("auditorium", "the auditorium"),
        ("infirmary", "the infirmary"),
    )),
    ("house", (
        ("mudroom", "the mudroom"),
        ("closet", "the coat closet"),
        ("sunroom", "the sunroom"),
        ("attic", "the attic"),
        ("basement", "the basement"),
        ("garage", "the garage"),
        ("nursery", "the nursery"),
        ("diningroom", "the dining room"),
    )),
)

# Physical collectible access credentials ONLY (no abstract PINs/passcodes!)
ACCESS_KEYS_TR = (
    ("keycard", "the keycard"),
    ("badge", "the security badge"),
    ("passcard", "the pass card"),
    ("key", "the brass key"),
    ("fob", "the key fob"),
    ("token", "the access token"),
    ("card", "the access card"),
    ("chip", "the access chip"),
)

CARGO_ITEMS_TR = (
    "parcel", "sample", "kit", "crate", "packet", "case", "drum", "cylinder",
    "bundle", "pouch", "bag", "tube", "carton", "folder", "dossier", "reel",
    "spool", "sensor", "filter", "lens", "valve", "gauge", "motor", "pump",
    "rotor", "drive", "disk", "tape", "cartridge", "blueprint", "scanner", "radio",
)

# 12 physically coherent consumable-only crafting domains, EACH with alternative recipes!
CRAFT_DOMAINS_TR = (
    (
        "bakery",
        ("flour", "water", "yeast", "egg", "sugar", "berry"),
        (
            ("flour", "water", "bread dough"),
            ("bread dough", "yeast", "baked loaf"),
            ("berry", "sugar", "berry jam"),
            ("egg", "sugar", "sweet glaze"),
            ("baked loaf", "berry jam", "jam toast"),
            ("bread dough", "sweet glaze", "sweet bun"),
            ("sweet bun", "berry jam", "filled pastry"),
            ("baked loaf", "sweet glaze", "filled pastry"),
            ("flour", "egg", "tart crust"),
            ("tart crust", "berry jam", "fruit tart"),
        ),
    ),
    (
        "woodshop",
        ("plank", "dowel", "glue", "hinge", "stain", "glass"),
        (
            ("plank", "dowel", "wood panel"),
            ("wood panel", "stain", "finished shelf"),
            ("plank", "glue", "wood frame"),
            ("wood frame", "glass", "window sash"),
            ("wood panel", "hinge", "cabinet door"),
            ("wood frame", "wood panel", "cabinet shell"),
            ("cabinet shell", "cabinet door", "wall cabinet"),
            ("cabinet shell", "window sash", "wall cabinet"),
            ("finished shelf", "wood frame", "wall shelf"),
        ),
    ),
    (
        "stationery desk",
        ("paper", "glue", "ink", "cardstock", "ribbon", "sticker"),
        (
            ("paper", "ink", "written letter"),
            ("paper", "glue", "paper envelope"),
            ("written letter", "paper envelope", "sealed letter"),
            ("cardstock", "ink", "printed card"),
            ("cardstock", "ribbon", "gift tag"),
            ("sealed letter", "sticker", "labeled mail"),
            ("printed card", "paper envelope", "mailed card"),
            ("mailed card", "sticker", "labeled mail"),
            ("printed card", "gift tag", "greeting pack"),
        ),
    ),
    (
        "sandwich counter",
        ("bread", "lettuce", "tomato", "cheese", "pickle", "mustard"),
        (
            ("bread", "cheese", "cheese toast"),
            ("lettuce", "tomato", "fresh salad"),
            ("bread", "mustard", "spiced bread"),
            ("spiced bread", "cheese", "cheese sandwich"),
            ("cheese sandwich", "lettuce", "deli sandwich"),
            ("deli sandwich", "tomato", "club sandwich"),
            ("cheese toast", "fresh salad", "lunch plate"),
            ("club sandwich", "pickle", "lunch plate"),
        ),
    ),
    (
        "drink bar",
        ("lemon", "honey", "tea", "ice", "mint", "ginger"),
        (
            ("lemon", "honey", "lemon honey mix"),
            ("tea", "ice", "iced tea"),
            ("mint", "lemon", "mint lemon mix"),
            ("iced tea", "lemon honey mix", "honey iced tea"),
            ("iced tea", "mint lemon mix", "mint iced tea"),
            ("lemon honey mix", "ginger", "ginger citrus mix"),
            ("honey iced tea", "mint", "house cooler"),
            ("mint iced tea", "honey", "house cooler"),
        ),
    ),
    (
        "hardware assembly",
        ("bolt", "nut", "bracket", "rod", "wheel", "axle"),
        (
            ("bolt", "nut", "bolt set"),
            ("wheel", "axle", "wheel assembly"),
            ("rod", "bracket", "corner brace"),
            ("corner brace", "bolt set", "base frame"),
            ("base frame", "wheel assembly", "rolling cart"),
            ("bracket", "bolt set", "wall mount"),
            ("wall mount", "rod", "shelf bracket"),
            ("base frame", "corner brace", "heavy frame"),
            ("heavy frame", "wheel assembly", "rolling cart"),
        ),
    ),
    (
        "electronics kit",
        ("wire", "switch", "bulb", "resistor", "board", "plug"),
        (
            ("wire", "plug", "power cord"),
            ("board", "resistor", "circuit board"),
            ("switch", "wire", "switch lead"),
            ("bulb", "power cord", "desk light"),
            ("circuit board", "switch lead", "control board"),
            ("control board", "desk light", "light kit"),
            ("circuit board", "desk light", "light kit"),
            ("control board", "power cord", "wired panel"),
        ),
    ),
    (
        "camp outfitter",
        ("tarp", "pole", "cord", "stake", "pad", "liner"),
        (
            ("tarp", "pole", "tent canopy"),
            ("cord", "stake", "tie line"),
            ("tent canopy", "tie line", "pitched tent"),
            ("pad", "liner", "sleeping roll"),
            ("pitched tent", "sleeping roll", "camp bundle"),
            ("tarp", "cord", "rain fly"),
            ("rain fly", "pole", "pitched tent"),
            ("rain fly", "sleeping roll", "bivy pack"),
        ),
    ),
    (
        "plant nursery",
        ("soil", "seed", "compost", "planter", "mulch", "water"),
        (
            ("soil", "compost", "potting mix"),
            ("planter", "potting mix", "filled planter"),
            ("filled planter", "seed", "seeded pot"),
            ("seeded pot", "water", "watered pot"),
            ("watered pot", "mulch", "garden starter"),
            ("planter", "soil", "basic pot"),
            ("basic pot", "seed", "seeded pot"),
            ("planter", "mulch", "mulched pot"),
        ),
    ),
    (
        "first aid station",
        ("gauze", "tape", "ointment", "swab", "pad", "wrap"),
        (
            ("gauze", "tape", "gauze strip"),
            ("swab", "ointment", "medicated swab"),
            ("gauze strip", "pad", "wound dressing"),
            ("wound dressing", "wrap", "wrapped dressing"),
            ("wrapped dressing", "medicated swab", "first aid pouch"),
            ("gauze", "pad", "thick pad"),
            ("thick pad", "tape", "wound dressing"),
            ("tape", "pad", "adhesive pad"),
        ),
    ),
    (
        "gift counter",
        ("paper", "tape", "ribbon", "bow", "tag", "tissue"),
        (
            ("paper", "tape", "wrapped parcel"),
            ("ribbon", "bow", "ribbon bow"),
            ("tissue", "wrapped parcel", "lined parcel"),
            ("lined parcel", "ribbon bow", "decorated gift"),
            ("wrapped parcel", "ribbon bow", "decorated gift"),
            ("decorated gift", "tag", "finished present"),
            ("tissue", "tag", "tagged wrap"),
            ("paper", "ribbon", "tied wrap"),
        ),
    ),
    (
        "frame studio",
        ("wood", "cloth", "primer", "paint", "varnish", "wire"),
        (
            ("wood", "cloth", "stretched cloth"),
            ("stretched cloth", "primer", "primed canvas"),
            ("primed canvas", "paint", "painted canvas"),
            ("painted canvas", "varnish", "sealed painting"),
            ("sealed painting", "wire", "framed artwork"),
            ("painted canvas", "wire", "framed artwork"),
            ("cloth", "paint", "painted banner"),
            ("painted banner", "wood", "mounted banner"),
        ),
    ),
)

# Realistic land food-chain conflicts ONLY (zero glass-jar/aquatic/implausible pairs!)
FERRY_CONFLICTS_TR = (
    (("a wolf", "a sheep", "a bale of hay"), (
        (0, 1, "the wolf will eat the sheep"),
        (1, 2, "the sheep will eat the hay"),
    )),
    (("a fox", "a chicken", "a bag of grain"), (
        (0, 1, "the fox will eat the chicken"),
        (1, 2, "the chicken will eat the grain"),
    )),
    (("a cat", "a canary", "a bag of birdseed"), (
        (0, 1, "the cat will eat the canary"),
        (1, 2, "the canary will eat the birdseed"),
    )),
    (("a dog", "a duck", "a sack of corn"), (
        (0, 1, "the dog will chase the duck"),
        (1, 2, "the duck will eat the corn"),
    )),
    (("an owl", "a field mouse", "a sheaf of wheat"), (
        (0, 1, "the owl will eat the field mouse"),
        (1, 2, "the field mouse will eat the wheat"),
    )),
    (("a hawk", "a rabbit", "a bunch of carrots"), (
        (0, 1, "the hawk will eat the rabbit"),
        (1, 2, "the rabbit will eat the carrots"),
    )),
    (("a ferret", "a chick", "a sack of millet"), (
        (0, 1, "the ferret will eat the chick"),
        (1, 2, "the chick will eat the millet"),
    )),
    (("a coyote", "a goat", "a head of cabbage"), (
        (0, 1, "the coyote will attack the goat"),
        (1, 2, "the goat will eat the cabbage"),
    )),
    (("a falcon", "a pigeon", "a sack of barley"), (
        (0, 1, "the falcon will eat the pigeon"),
        (1, 2, "the pigeon will eat the barley"),
    )),
    (("a snake", "a mouse", "a wedge of cheese"), (
        (0, 1, "the snake will eat the mouse"),
        (1, 2, "the mouse will eat the cheese"),
    )),
)

# Non-isomorphic 4-item conflict topologies for TRAIN (disjoint pairs, 3-edge chain, star)
FERRY_4ITEM_TR = (
    # Disjoint 2-edge pair: (0-1) and (2-3)
    (("a wolf", "a sheep", "a cat", "a canary"), (
        (0, 1, "the wolf will eat the sheep"),
        (2, 3, "the cat will eat the canary"),
    )),
    (("a fox", "a chicken", "an owl", "a field mouse"), (
        (0, 1, "the fox will eat the chicken"),
        (2, 3, "the owl will eat the field mouse"),
    )),
    (("a hawk", "a rabbit", "a snake", "a mouse"), (
        (0, 1, "the hawk will eat the rabbit"),
        (2, 3, "the snake will eat the mouse"),
    )),
    # 3-edge chain: 0-1, 1-2, 2-3
    (("a wolf", "a fox", "a chicken", "a bag of grain"), (
        (0, 1, "the wolf will attack the fox"),
        (1, 2, "the fox will eat the chicken"),
        (2, 3, "the chicken will eat the grain"),
    )),
    (("a hawk", "a snake", "a mouse", "a wedge of cheese"), (
        (0, 1, "the hawk will eat the snake"),
        (1, 2, "the snake will eat the mouse"),
        (2, 3, "the mouse will eat the cheese"),
    )),
    # Star: 0 conflicts with 1, 2, and 3
    (("a fox", "a chicken", "a duck", "a rabbit"), (
        (0, 1, "the fox will eat the chicken"),
        (0, 2, "the fox will eat the duck"),
        (0, 3, "the fox will eat the rabbit"),
    )),
    (("a coyote", "a sheep", "a goat", "a chicken"), (
        (0, 1, "the coyote will attack the sheep"),
        (0, 2, "the coyote will attack the goat"),
        (0, 3, "the coyote will eat the chicken"),
    )),
)

FERRY_SAFE_CARGO_TR = (
    ("a crate of books", "a wooden chair", "a brass lamp", "a rolled rug"),
    ("a canvas tent", "a wool blanket", "a camp lantern", "a water jug"),
    ("a leather bag", "a copper kettle", "a cedar stool", "a clay vase"),
    ("a steel toolbox", "a folded tarp", "a glass pitcher", "a length of rope"),
    ("a wooden crate", "a woven basket", "a painted frame", "a tin bucket"),
    ("a stack of folders", "a desk clock", "a porcelain mug", "a fabric banner"),
)

# Exclude 'I' (ambiguous with 1/pronoun)
GRAPH_NODES_TR = ("A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M")

# Clean single-word positive-index scoring models (explicitly framed as fictional positive indices)
CAUSAL_MONOTONIC_TR = (
    ("rainfall", "runoff", "moisture", "growth", "yield"),
    ("sunlight", "warmth", "snowmelt", "stream", "level"),
    ("practice", "skill", "accuracy", "score", "rating"),
    ("budget", "staffing", "output", "shipments", "revenue"),
    ("traffic", "queue", "waiting", "delay", "surcharge"),
    ("voltage", "current", "power", "heating", "demand"),
    ("seedlings", "canopy", "shade", "cooling", "comfort"),
    ("visitors", "orders", "baking", "batches", "sales"),
)

# Genuine monotone Boolean operational/event chains (used strictly with AND/OR, never NOT!)
CAUSAL_BOOL_TR = (
    ("storm", "outage", "backup", "alarm", "lockdown"),
    ("leak", "drop", "sensor", "valve", "shutdown"),
    ("freeze", "ice", "skid", "slip", "stop"),
    ("smoke", "heat", "detector", "sprinkler", "evacuate"),
    ("surge", "trip", "breaker", "alert", "reset"),
    ("rain", "mud", "detour", "slowdown", "delay"),
)


# ---------------------------------------------------------------------------
# Disjointness helpers (covering ALL rendered v2 entity categories!)
# ---------------------------------------------------------------------------

_STOP_ART = frozenset({"a", "an", "of", "the", "&"})


def stem_variants(word):
    w = word.lower().strip(".,?!'\"()")
    out = {w}
    if len(w) >= 3:
        out.add(w + "s")
        out.add(w + "es")
        if w.endswith("es") and len(w) > 4:
            out.add(w[:-2])
        if w.endswith("s") and len(w) > 3:
            out.add(w[:-1])
        if w.endswith("ies") and len(w) > 4:
            out.add(w[:-3] + "y")
        if w.endswith("y") and len(w) > 3:
            out.add(w[:-1] + "ies")
    return out


def _collect_words(held):
    words = set()
    merch = MERCHANDISE_HE if held else MERCHANDISE_TR
    for sg, pl in merch:
        words.update((sg, pl))
    for dom in (LIQUID_DOMAINS_HE if held else LIQUID_DOMAINS_TR):
        words.update(dom["colors"])
        words.update(dom["vessels"])
        words.update(dom["liquids"])
    words.update(GASES_HE if held else GASES_TR)
    words.update(POWDERS_HE if held else POWDERS_TR)
    words.update(GRANULARS_HE if held else GRANULARS_TR)
    words.update(WAREHOUSES_HE if held else WAREHOUSES_TR)
    words.update(PEOPLE_HE if held else PEOPLE_TR)
    for bname, rms in (BUILDINGS_ROOMS_HE if held else BUILDINGS_ROOMS_TR):
        words.add(bname)
        for rid, rlbl in rms:
            words.update((rid, rlbl))
    for kid, klbl in (ACCESS_KEYS_HE if held else ACCESS_KEYS_TR):
        words.update((kid, klbl))
    words.update(CARGO_ITEMS_HE if held else CARGO_ITEMS_TR)
    for dname, bases, rules in (CRAFT_DOMAINS_HE if held else CRAFT_DOMAINS_TR):
        words.add(dname)
        words.update(bases)
        for a, b, o in rules:
            words.update((a, b, o))
    words.update(GRAPH_NODES_HE if held else GRAPH_NODES_TR)
    for grp in (CAUSAL_MONOTONIC_HE if held else CAUSAL_MONOTONIC_TR):
        words.update(grp)
    for grp in (CAUSAL_BOOL_HE if held else CAUSAL_BOOL_TR):
        words.update(grp)
    for items, _ in (FERRY_CONFLICTS_HE if held else FERRY_CONFLICTS_TR):
        words.update(items)
    for items, _ in (FERRY_4ITEM_HE if held else FERRY_4ITEM_TR):
        words.update(items)
    for grp in (FERRY_SAFE_CARGO_HE if held else FERRY_SAFE_CARGO_TR):
        words.update(grp)
    return words


def all_tokens(held):
    """Lowercase set of all individual entity word tokens across all v2 pools for the given split."""
    out = set()
    for item in _collect_words(held):
        for tok in item.replace("'s", "").split():
            tl = tok.lower().strip(".,?!'\"()")
            if tl and tl not in _STOP_ART:
                out.add(tl)
    return out


def all_stems(held):
    """Lowercase set of all stem variants across all v2 pools for the given split."""
    out = set()
    for tok in all_tokens(held):
        out |= stem_variants(tok)
    return out


# ---------------------------------------------------------------------------
# Generic acknowledgment pools & helper (not part of `_collect_words` splits)
# ---------------------------------------------------------------------------

ACKS_REMEMBER_SHORT = (
    "Got it.",
    "Noted.",
    "Understood.",
    "Saved.",
    "Sure, noted.",
    "Will do.",
    "Okay, got it.",
    "All set.",
    "Logged.",
    "Recorded.",
    "Copy that.",
    "Noted, thanks.",
    "I've got that down.",
    "Got that saved.",
    "Okay, noted.",
)

ACKS_REMEMBER_CONFIRM = (
    "Got it: {subj}'s {attr} is {val}.",
    "Noted: {subj}'s {attr} is {val}.",
    "I'll remember that {subj}'s {attr} is {val}.",
    "Saved {subj}'s {attr} as {val}.",
    "Okay, I have {subj}'s {attr} down as {val}.",
    "Sure thing, {subj}'s {attr} is {val}.",
    "Logged {subj}'s {attr} as {val}.",
    "Got it, {subj}'s {attr} is {val}.",
)

ACKS_UPDATE_SHORT = (
    "Updated.",
    "Got the update.",
    "Changed it, thanks.",
    "All set, updated.",
    "Noted the change.",
    "Updated that.",
)

ACKS_UPDATE_CONFIRM = (
    "Updated: {subj}'s {attr} is now {val}.",
    "Got it, changed {subj}'s {attr} to {val}.",
    "Noted the update, {subj}'s {attr} is {val} now.",
    "Okay, I updated {subj}'s {attr} to {val}.",
    "Changed {subj}'s {attr} to {val}.",
)

ACKS_DONE_SHORT = (
    "Done.",
    "All set.",
    "Saved.",
    "Updated.",
    "Finished.",
    "Complete.",
    "Got it, done.",
    "All done.",
    "Taken care of.",
    "Okay, done.",
)

ACKS_WRITE_CONFIRM = (
    "Saved to {file}.",
    "Written to {file}.",
    "Updated {file}.",
    "Done, saved {file}.",
    "All set, {file} is updated.",
    "Wrote that to {file}.",
)

ACKS_APPEND_CONFIRM = (
    "Appended to {file}.",
    "Added that to {file}.",
    "Updated {file}.",
    "Done, appended to {file}.",
    "Added to {file}.",
)

ACKS_CHAT_OK = (
    "Sounds good, ask anytime.",
    "Got it, let me know if you have another question.",
    "Sure, happy to help whenever.",
    "No problem, ask anytime.",
    "Alright, ready when you are.",
    "All good, let me know what's next.",
)


def gen_ack(r, kind="done", **ctx):
    """Generic acknowledgment generator for memory, file tools, and conversational turns."""
    if kind == "update":
        if ctx.get("subj") and ctx.get("attr") and ctx.get("val") and r.random() < 0.60:
            return r.choice(ACKS_UPDATE_CONFIRM).format(**ctx)
        return r.choice(ACKS_UPDATE_SHORT)
    if kind == "remember":
        if r.random() < 0.04:
            return "ok"
        if ctx.get("subj") and ctx.get("attr") and ctx.get("val") and r.random() < 0.42:
            return r.choice(ACKS_REMEMBER_CONFIRM).format(**ctx)
        return r.choice(ACKS_REMEMBER_SHORT)
    if kind == "write":
        if r.random() < 0.12:
            return "done"
        if ctx.get("file") and r.random() < 0.45:
            return r.choice(ACKS_WRITE_CONFIRM).format(**ctx)
        return r.choice(ACKS_DONE_SHORT)
    if kind == "append":
        if r.random() < 0.12:
            return "done"
        if ctx.get("file") and r.random() < 0.50:
            return r.choice(ACKS_APPEND_CONFIRM).format(**ctx)
        return r.choice(ACKS_DONE_SHORT)
    if kind == "chat_ok":
        return r.choice(ACKS_CHAT_OK)
    if r.random() < 0.12:
        return "done"
    return r.choice(ACKS_DONE_SHORT)


# Curated clean single-word containers, objects, and concrete places for general tasks
CLEAN_CONTAINERS = tuple(dict.fromkeys(
    sg for sg, _ in (CONTAINERS_IN_TR + CONTAINERS_IN_HE + SURFACES_ON_TR + SURFACES_ON_HE)
    if " " not in sg and sg.isalpha()
))

CLEAN_OBJECTS = tuple(dict.fromkeys(
    sg for sg, _ in (
        SMALL_OBJECTS_TR + SMALL_OBJECTS_HE + TOOLS_TR + TOOLS_HE
        + MERCHANDISE_TR + MERCHANDISE_HE + FOODS_COUNTABLE_TR + FOODS_COUNTABLE_HE
    )
    if " " not in sg and sg.isalpha()
))

CLEAN_PLACES = tuple(dict.fromkeys(
    [f"in the {sg}" for sg, _ in CONTAINERS_IN_TR if " " not in sg]
    + [f"by the {sg}" for sg, _ in CONTAINERS_IN_TR[:12] if " " not in sg]
    + [f"on the {sg}" for sg, _ in SURFACES_ON_TR if " " not in sg]
    + [f"under the {sg}" for sg, _ in SURFACES_ON_TR[:8] if " " not in sg]
    + [f"in {rlbl}" for _, rms in BUILDINGS_ROOMS_TR for _, rlbl in rms if rlbl.startswith("the ")]
))

