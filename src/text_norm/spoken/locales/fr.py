"""French spoken-normalization vocabulary and grammar."""

from __future__ import annotations

import re

from .base import SpokenLocale, make_number_words

_NUMBER_WORDS = make_number_words('fr')


def _clock_words(hour: int, minute: int | None, meridiem: str | None) -> str:
    # Heure is feminine: une heure, vingt et une heures.
    if hour == 1:
        result = 'une heure'
    else:
        result = re.sub(r'\bun$', 'une', _NUMBER_WORDS(hour)) + ' heures'
    if minute not in (None, 0):
        result += f" {_NUMBER_WORDS(minute)}"
    return result


def _ordinal_words(value: int, before: str, after: str) -> str:
    # Only the first day of a month is an ordinal; the rest read as cardinals.
    return 'premier' if value == 1 else _NUMBER_WORDS(value)


LOCALE = SpokenLocale(
    language='fr',
    number_words=_NUMBER_WORDS,
    clock_words=_clock_words,
    digit_separator=' ',
    decimal_template='{integer} {decimal} {fraction}',
    negative_template='moins {number}',
    one_quantity_word=None,
    quantity_unit_separator=' ',
    grouping_separator=' ',
    round_the_clock='vingt-quatre heures sur vingt-quatre, sept jours sur sept',
    all_day='vingt-quatre heures sur vingt-quatre',
    all_day_hour_aliases=('heure', 'heures'),
    clock_suffix_aliases=(),
    clock_consumes_meridiem=False,
    carbon_dioxide='C O deux',
    tech_letter_words={'K': 'K', 'D': 'D', 'G': 'G'},
    range_template='{start} à {end}',
    decimal_word='virgule',
    percent_word='pour cent',
    currency_magnitudes={'mille': ('mille', ''),
     'million': ('million', 'de'),
     'millions': ('millions', 'de'),
     'milliard': ('milliard', 'de'),
     'milliards': ('milliards', 'de')},
    currency_words={'USD': 'dollars',
     'EUR': 'euros',
     'GBP': 'livres',
     'JPY': 'yens',
     'KRW': 'wons sud-coréens',
     'VND': 'dôngs vietnamiens',
     'BRL': 'réaux brésiliens',
     'CNY': 'yuans chinois',
     'INR': 'roupies indiennes',
     'CHF': 'francs suisses',
     'CAD': 'dollars canadiens',
     'AUD': 'dollars australiens'},
    currency_alias_words={},
    currency_singular_words={'USD': 'dollar',
     'EUR': 'euro',
     'GBP': 'livre',
     'JPY': 'yen',
     'KRW': 'won sud-coréen',
     'VND': 'dông vietnamien',
     'BRL': 'réal brésilien',
     'CNY': 'yuan chinois',
     'INR': 'roupie indienne',
     'CHF': 'franc suisse',
     'CAD': 'dollar canadien',
     'AUD': 'dollar australien'},
    currency_feminine_one=frozenset({'GBP', 'INR'}),
    feminine_one_word='une',
    currency_attributive_nouns=frozenset(),
    currency_magnitude_one_words={},
    currency_connector_elision_vowels='aeiouéèêë',
    unit_words={'kg': 'kilogrammes',
     'g': 'grammes',
     'km': 'kilomètres',
     'mi': 'miles',
     'm': 'mètres',
     'cm': 'centimètres',
     'mm': 'millimètres',
     '°c': 'degrés Celsius',
     'mah': 'milliampères-heures',
     'w': 'watts',
     'kw': 'kilowatts',
     'gb': 'gigaoctets',
     'mb': 'mégaoctets',
     'ghz': 'gigahertz',
     'mp': 'mégapixels',
     'm²': 'mètres carrés',
     'cm²': 'centimètres carrés',
     'km²': 'kilomètres carrés',
     'm³': 'mètres cubes',
     'cm³': 'centimètres cubes',
     'ha': 'hectares',
     'l': 'litres',
     'ml': 'millilitres',
     'mg': 'milligrammes',
     'kwh': 'kilowattheures',
     'tb': 'téraoctets',
     'mhz': 'mégahertz'},
    unit_singular_words={'kg': 'kilogramme',
     'g': 'gramme',
     'km': 'kilomètre',
     'mi': 'mile',
     'm': 'mètre',
     'cm': 'centimètre',
     'mm': 'millimètre',
     '°c': 'degré Celsius',
     'mah': 'milliampère-heure',
     'w': 'watt',
     'kw': 'kilowatt',
     'gb': 'gigaoctet',
     'mb': 'mégaoctet',
     'ghz': 'gigahertz',
     'mp': 'mégapixel',
     'm²': 'mètre carré',
     'cm²': 'centimètre carré',
     'km²': 'kilomètre carré',
     'm³': 'mètre cube',
     'cm³': 'centimètre cube',
     'ha': 'hectare',
     'l': 'litre',
     'ml': 'millilitre',
     'mg': 'milligramme',
     'kwh': 'kilowattheure',
     'tb': 'téraoctet',
     'mhz': 'mégahertz'},
    unit_feminine_one=frozenset(),
    unit_aliases={},
    rate_template='{quantity} {numerator} par {denominator}',
    rate_denominator_words={
        'h': 'heure',
        's': 'seconde',
        'min': 'minute',
        'd': 'jour',
    },
    rate_denominator_aliases={
        'heures': 'h',
        'secondes': 's',
        'minutes': 'min',
        'jours': 'd',
    },
    ordinal_words=_ordinal_words,
    decimal_fraction_number=True,
    bare_hour_clock=True,
    degree_words=('degré', 'degrés'),
)
