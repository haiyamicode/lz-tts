"""Indonesian spoken-normalization vocabulary and grammar.

An ordinal is written "ke-19" (kesembilan belas): the "ke-" stays as written and the number reads as a cardinal,
so no ordinal reading is set.
"""

from __future__ import annotations

from .base import SpokenLocale, make_number_words

_NUMBER_WORDS = make_number_words('id')


def _clock_words(hour: int, minute: int | None, meridiem: str | None) -> str:
    # "pukul 07.30" reads "pukul tujuh tiga puluh": the minutes follow the hour with no word between.
    result = _NUMBER_WORDS(hour)
    if minute not in (None, 0):
        result += f" {_NUMBER_WORDS(minute)}"
    return result


LOCALE = SpokenLocale(
    language='id',
    number_words=_NUMBER_WORDS,
    clock_words=_clock_words,
    digit_separator=' ',
    decimal_template='{integer} {decimal} {fraction}',
    negative_template='minus {number}',
    one_quantity_word=None,
    quantity_unit_separator=' ',
    grouping_separator='.',
    round_the_clock='dua puluh empat jam sehari, tujuh hari seminggu',
    all_day='dua puluh empat jam sehari',
    all_day_hour_aliases=('jam',),
    clock_suffix_aliases=(),
    clock_consumes_meridiem=False,
    carbon_dioxide='se o dua',
    tech_letter_words={'K': 'ka', 'D': 'de', 'G': 'ge'},
    range_template='{start} sampai {end}',
    decimal_word='koma',
    percent_word='persen',
    currency_magnitudes={'ribu': ('ribu', ''), 'juta': ('juta', ''), 'miliar': ('miliar', ''), 'triliun': ('triliun', '')},
    currency_words={'USD': 'dolar Amerika',
     'EUR': 'euro',
     'GBP': 'pound sterling',
     'JPY': 'yen',
     'KRW': 'won Korea',
     'VND': 'dong Vietnam',
     'IDR': 'rupiah',
     'BRL': 'real Brasil',
     'CNY': 'yuan',
     'INR': 'rupee India',
     'CHF': 'franc Swiss',
     'CAD': 'dolar Kanada',
     'AUD': 'dolar Australia'},
    currency_alias_words={'$': 'dolar', 'US$': 'dolar Amerika'},
    currency_singular_words={},
    currency_feminine_one=frozenset(),
    feminine_one_word=None,
    currency_attributive_nouns=frozenset(),
    currency_magnitude_one_words={},
    currency_connector_elision_vowels='',
    unit_words={'kg': 'kilogram',
     'g': 'gram',
     'km': 'kilometer',
     'mi': 'mil',
     'm': 'meter',
     'cm': 'sentimeter',
     'mm': 'milimeter',
     '°c': 'derajat Celsius',
     'mah': 'miliampere jam',
     'w': 'watt',
     'kw': 'kilowatt',
     'gb': 'gigabita',
     'mb': 'megabita',
     'ghz': 'gigahertz',
     'mp': 'megapiksel',
     'm²': 'meter persegi',
     'cm²': 'sentimeter persegi',
     'km²': 'kilometer persegi',
     'm³': 'meter kubik',
     'cm³': 'sentimeter kubik',
     'ha': 'hektare',
     'l': 'liter',
     'ml': 'mililiter',
     'mg': 'miligram',
     'kwh': 'kilowatt jam',
     'tb': 'terabita',
     'mhz': 'megahertz',
     'lb': 'pon',
     'oz': 'ons',
     'fl oz': 'ons cairan',
     'ft': 'kaki',
     'in': 'inci',
     'yd': 'yard',
     'gal': 'galon',
     '°f': 'derajat Fahrenheit',
     'ft²': 'kaki persegi',
     'psi': 'P S I',
     'hr': 'jam',
     'min': 'menit',
     'sec': 'detik'},
    unit_singular_words={},
    unit_feminine_one=frozenset(),
    unit_aliases={},
    rate_template='{quantity} {numerator} per {denominator}',
    rate_denominator_words={
        'h': 'jam',
        's': 'detik',
        'min': 'menit',
        'd': 'hari',
    },
    rate_denominator_aliases={
        'jam': 'h',
        'detik': 's',
        'menit': 'min',
        'hari': 'd',
    },
    decimal_fraction_number=True,
    bare_hour_clock=False,
    degree_words=('derajat', 'derajat'),
)
