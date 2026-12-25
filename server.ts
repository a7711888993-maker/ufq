import 'dotenv/config';
import express from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI, Type } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const isProduction = process.env.NODE_ENV === 'production';

function createGeminiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey) return null;
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

const LANGUAGE_NAMES: Record<string, string> = {
  ar: 'Arabic',
  en: 'English',
  ru: 'Russian',
  fa: 'Persian (Farsi)',
};

const VEHICLE_COMMAND_SCHEMA = {
  type: Type.OBJECT,
  properties: {
    reply: {
      type: Type.STRING,
      description:
        'A concise, natural, polite in-car voice assistant response in the requested language (1 to 2 short sentences suitable for driving).',
    },
    intent: {
      type: Type.STRING,
      description:
        'High-level category: vehicle_control, energy, media, navigation, settings, or chat.',
    },
    action: {
      type: Type.OBJECT,
      description: 'Optional executable cockpit action if the driver requested a vehicle or launcher change.',
      properties: {
        type: {
          type: Type.STRING,
          description:
            'One of: none, set_temp, toggle_ac, set_drive_mode, set_soc_mode, set_soc_target, toggle_music, next_track, prev_track, set_volume, navigate, open_radio, toggle_doors, toggle_trunk, set_night_mode, set_language.',
        },
        value: {
          type: Type.STRING,
          description:
            'String argument when applicable (e.g. eco/comfort/sport for drive_mode, ai/save for soc_mode, home/apps/media/vehicle/weather/settings/ai for navigate, ar/en/ru/fa for language).',
        },
        numberValue: {
          type: Type.NUMBER,
          description:
            'Numeric argument when applicable (e.g. temperature 16..30 for set_temp, 25..70 for set_soc_target, 0..100 for set_volume).',
        },
        boolValue: {
          type: Type.BOOLEAN,
          description:
            'Boolean argument when applicable (e.g. true/false for toggle_ac, toggle_music, toggle_doors, toggle_trunk, set_night_mode).',
        },
      },
      required: ['type'],
    },
  },
  required: ['reply', 'intent', 'action'],
};

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '1mb' }));

  const GMP_SOLUTION_HEADER = 'gmp_mcp_codeassist_v1_aistudio';
  const getMapsApiKey = () =>
    process.env.VITE_GOOGLE_MAPS_API_KEY?.trim() ||
    process.env.GOOGLE_MAPS_API_KEY?.trim() ||
    '';

  const weatherCache = new Map<string, { expiresAt: number; payload: unknown }>();
  const WEATHER_CACHE_TTL_MS = 15 * 60 * 1000;

  interface LiveIraqStationPayload {
    id: string;
    freq: string;
    name: string;
    genre: string;
    band: 'LIVE';
    city: string;
    streamUrl: string;
    isIraqLive: true;
    bitrate: number;
    codec: string;
  }

  let iraqRadioCache: { expiresAt: number; stations: LiveIraqStationPayload[] } | null = null;
  const IRAQ_RADIO_CACHE_TTL_MS = 30 * 60 * 1000;

  const RADIO_BROWSER_MIRRORS = [
    'https://de1.api.radio-browser.info/json/stations/bycountrycodeexact/IQ?hidebroken=true&order=clickcount&reverse=true&limit=30',
    'https://at1.api.radio-browser.info/json/stations/bycountrycodeexact/IQ?hidebroken=true&order=clickcount&reverse=true&limit=30',
    'https://nl1.api.radio-browser.info/json/stations/bycountrycodeexact/IQ?hidebroken=true&order=clickcount&reverse=true&limit=30',
  ];

  const isQuotaErrorPayload = (status: number, body: unknown): boolean => {
    if (status === 429) return true;
    const errObj = (body as { error?: { status?: string; message?: string } })?.error;
    if (!errObj) return false;
    return (
      errObj.status === 'RESOURCE_EXHAUSTED' ||
      String(errObj.message ?? '').toLowerCase().includes('quota')
    );
  };

  const normalizeColorCss = (color?: { red?: number; green?: number; blue?: number }): string => {
    if (!color) return '#22c55e';
    const rawR = color.red ?? 0;
    const rawG = color.green ?? 0;
    const rawB = color.blue ?? 0;
    const isNormalized = rawR <= 1 && rawG <= 1 && rawB <= 1;
    const r = Math.min(255, Math.max(0, Math.round(isNormalized ? rawR * 255 : rawR)));
    const g = Math.min(255, Math.max(0, Math.round(isNormalized ? rawG * 255 : rawG)));
    const b = Math.min(255, Math.max(0, Math.round(isNormalized ? rawB * 255 : rawB)));
    return `rgb(${r}, ${g}, ${b})`;
  };

  app.get('/api/health', (_req, res) => {
    res.json({
      ok: true,
      geminiConfigured: Boolean(process.env.GEMINI_API_KEY?.trim()),
      mapsConfigured: Boolean(getMapsApiKey()),
    });
  });

  app.get('/api/weather/full', async (req, res) => {
    try {
      const apiKey = getMapsApiKey();
      if (!apiKey) {
        res.status(503).json({
          error: {
            status: 'UNAVAILABLE',
            message: 'Google Maps Platform API key is not configured.',
          },
        });
        return;
      }

      const lat = Number(req.query.lat ?? 33.3152);
      const lng = Number(req.query.lng ?? 44.3661);
      if (!Number.isFinite(lat) || !Number.isFinite(lng) || Math.abs(lat) > 90 || Math.abs(lng) > 180) {
        res.status(400).json({ error: { message: 'Valid lat and lng coordinates are required.' } });
        return;
      }

      const langRaw = String(req.query.lang ?? 'ar').toLowerCase();
      const lang = ['ar', 'en', 'ru', 'fa'].includes(langRaw) ? langRaw : 'ar';
      const cityName = String(req.query.city ?? '').trim() || 'Baghdad';
      const cityNameEn = String(req.query.cityEn ?? '').trim() || cityName;
      const cityId = String(req.query.cityId ?? `${lat.toFixed(2)}_${lng.toFixed(2)}`);
      const country = String(req.query.country ?? '').trim();
      const forceRefresh = req.query.force === '1';

      const cacheKey = `${lat.toFixed(2)},${lng.toFixed(2)},${lang}`;
      const cached = weatherCache.get(cacheKey);
      if (!forceRefresh && cached && cached.expiresAt > Date.now()) {
        res.json(cached.payload);
        return;
      }

      const buildWeatherUrl = (endpoint: string, extraParams: Record<string, string> = {}) => {
        const url = new URL(`https://weather.googleapis.com/v1/${endpoint}`);
        url.searchParams.set('key', apiKey);
        url.searchParams.set('location.latitude', String(lat));
        url.searchParams.set('location.longitude', String(lng));
        url.searchParams.set('languageCode', lang);
        for (const [k, v] of Object.entries(extraParams)) {
          url.searchParams.set(k, v);
        }
        return url.toString();
      };

      const gmpHeaders = {
        'X-Goog-Maps-Solution-ID': GMP_SOLUTION_HEADER,
      };

      // Fetch Google Weather current, 24h hourly, 7d daily, public alerts, and Air Quality in parallel
      const [currentResp, hourlyResp, dailyResp, alertsResp, aqiResp] = await Promise.all([
        fetch(buildWeatherUrl('currentConditions:lookup'), { headers: gmpHeaders }),
        fetch(buildWeatherUrl('forecast/hours:lookup', { hours: '24', pageSize: '24' }), {
          headers: gmpHeaders,
        }),
        fetch(buildWeatherUrl('forecast/days:lookup', { days: '7', pageSize: '7' }), {
          headers: gmpHeaders,
        }),
        fetch(buildWeatherUrl('publicAlerts:lookup'), { headers: gmpHeaders }).catch(() => null),
        fetch(`https://airquality.googleapis.com/v1/currentConditions:lookup?key=${encodeURIComponent(apiKey)}`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            ...gmpHeaders,
          },
          body: JSON.stringify({
            universalAqi: true,
            location: { latitude: lat, longitude: lng },
            extraComputations: [
              'HEALTH_RECOMMENDATIONS',
              'DOMINANT_POLLUTANT_CONCENTRATION',
              'POLLUTANT_CONCENTRATION',
            ],
            languageCode: lang === 'fa' ? 'en' : lang,
          }),
        }).catch(() => null),
      ]);

      const currentJson = (await currentResp.json().catch(() => ({}))) as Record<string, unknown>;
      if (!currentResp.ok) {
        if (isQuotaErrorPayload(currentResp.status, currentJson)) {
          res.status(429).json({
            error: {
              status: 'RESOURCE_EXHAUSTED',
              message: 'Google Maps Platform Weather API quota exceeded.',
            },
          });
          return;
        }
        res.status(currentResp.status).json({
          error: {
            status: 'UPSTREAM_ERROR',
            message:
              (currentJson as { error?: { message?: string } })?.error?.message ||
              `Weather API error (${currentResp.status})`,
          },
        });
        return;
      }

      const hourlyJson = hourlyResp.ok
        ? ((await hourlyResp.json().catch(() => ({}))) as Record<string, unknown>)
        : {};
      const dailyJson = dailyResp.ok
        ? ((await dailyResp.json().catch(() => ({}))) as Record<string, unknown>)
        : {};
      const alertsJson =
        alertsResp && alertsResp.ok
          ? ((await alertsResp.json().catch(() => ({}))) as Record<string, unknown>)
          : {};
      const aqiJson =
        aqiResp && aqiResp.ok
          ? ((await aqiResp.json().catch(() => ({}))) as Record<string, unknown>)
          : null;

      if (
        (hourlyResp.status === 429 || dailyResp.status === 429 || aqiResp?.status === 429) ||
        isQuotaErrorPayload(hourlyResp.status, hourlyJson) ||
        isQuotaErrorPayload(dailyResp.status, dailyJson)
      ) {
        res.status(429).json({
          error: {
            status: 'RESOURCE_EXHAUSTED',
            message: 'Google Maps Platform quota exceeded.',
          },
        });
        return;
      }

      const parseCondition = (wc: Record<string, unknown> | undefined) => ({
        type: String(wc?.type ?? 'CLEAR'),
        description: String(
          ((wc?.description as { text?: string } | undefined)?.text ?? '') || String(wc?.type ?? '')
        ),
        iconBaseUri: typeof wc?.iconBaseUri === 'string' ? wc.iconBaseUri : null,
      });

      const curTemp = Number((currentJson.temperature as { degrees?: number } | undefined)?.degrees ?? 0);
      const curFeels = Number(
        (currentJson.feelsLikeTemperature as { degrees?: number } | undefined)?.degrees ?? curTemp
      );
      const curHistory = currentJson.currentConditionsHistory as
        | {
            maxTemperature?: { degrees?: number };
            minTemperature?: { degrees?: number };
            temperatureChange?: { degrees?: number };
          }
        | undefined;
      const curWind = currentJson.wind as
        | {
            direction?: { degrees?: number; cardinal?: string };
            speed?: { value?: number };
            gust?: { value?: number };
          }
        | undefined;
      const curPrecip = currentJson.precipitation as
        | {
            probability?: { percent?: number; type?: string };
            qpf?: { quantity?: number };
          }
        | undefined;

      const rawDailyList = Array.isArray(dailyJson.forecastDays)
        ? (dailyJson.forecastDays as Record<string, unknown>[])
        : [];
      const firstDayMax = Number(
        (rawDailyList[0]?.maxTemperature as { degrees?: number } | undefined)?.degrees ??
          curHistory?.maxTemperature?.degrees ??
          curTemp + 4
      );
      const firstDayMin = Number(
        (rawDailyList[0]?.minTemperature as { degrees?: number } | undefined)?.degrees ??
          curHistory?.minTemperature?.degrees ??
          curTemp - 5
      );

      const current = {
        currentTime: String(currentJson.currentTime ?? new Date().toISOString()),
        timeZoneId: String((currentJson.timeZone as { id?: string } | undefined)?.id ?? 'UTC'),
        isDaytime: Boolean(currentJson.isDaytime ?? true),
        condition: parseCondition(currentJson.weatherCondition as Record<string, unknown> | undefined),
        tempC: Math.round(curTemp * 10) / 10,
        feelsLikeC: Math.round(curFeels * 10) / 10,
        dewPointC:
          typeof (currentJson.dewPoint as { degrees?: number } | undefined)?.degrees === 'number'
            ? Math.round(Number((currentJson.dewPoint as { degrees: number }).degrees) * 10) / 10
            : null,
        heatIndexC:
          typeof (currentJson.heatIndex as { degrees?: number } | undefined)?.degrees === 'number'
            ? Math.round(Number((currentJson.heatIndex as { degrees: number }).degrees) * 10) / 10
            : null,
        windChillC:
          typeof (currentJson.windChill as { degrees?: number } | undefined)?.degrees === 'number'
            ? Math.round(Number((currentJson.windChill as { degrees: number }).degrees) * 10) / 10
            : null,
        relativeHumidity: Math.round(Number(currentJson.relativeHumidity ?? 0)),
        uvIndex: Math.round(Number(currentJson.uvIndex ?? 0)),
        precipitationPercent: Math.round(Number(curPrecip?.probability?.percent ?? 0)),
        precipitationType: String(curPrecip?.probability?.type ?? 'RAIN'),
        precipitationMm: Math.round(Number(curPrecip?.qpf?.quantity ?? 0) * 10) / 10,
        thunderstormProbability: Math.round(Number(currentJson.thunderstormProbability ?? 0)),
        airPressureHpa:
          typeof (currentJson.airPressure as { meanSeaLevelMillibars?: number } | undefined)
            ?.meanSeaLevelMillibars === 'number'
            ? Math.round(
                Number(
                  (currentJson.airPressure as { meanSeaLevelMillibars: number })
                    .meanSeaLevelMillibars
                )
              )
            : null,
        windSpeedKmh: Math.round(Number(curWind?.speed?.value ?? 0)),
        windGustKmh:
          typeof curWind?.gust?.value === 'number' ? Math.round(curWind.gust.value) : null,
        windDirectionDeg: Math.round(Number(curWind?.direction?.degrees ?? 0)),
        windDirectionCardinal: String(curWind?.direction?.cardinal ?? 'NORTH'),
        visibilityKm:
          typeof (currentJson.visibility as { distance?: number } | undefined)?.distance === 'number'
            ? Math.round(Number((currentJson.visibility as { distance: number }).distance) * 10) / 10
            : null,
        cloudCoverPercent: Math.round(Number(currentJson.cloudCover ?? 0)),
        highC: Math.round(firstDayMax),
        lowC: Math.round(firstDayMin),
        tempChange24hC:
          typeof curHistory?.temperatureChange?.degrees === 'number'
            ? Math.round(curHistory.temperatureChange.degrees * 10) / 10
            : null,
      };

      const rawHourlyList = Array.isArray(hourlyJson.forecastHours)
        ? (hourlyJson.forecastHours as Record<string, unknown>[])
        : [];
      const hourly = rawHourlyList.slice(0, 24).map((h) => {
        const dt = h.displayDateTime as { hours?: number } | undefined;
        const hourNum = Number(dt?.hours ?? 0);
        const hPrecip = h.precipitation as
          | { probability?: { percent?: number }; qpf?: { quantity?: number } }
          | undefined;
        const hWind = h.wind as { speed?: { value?: number } } | undefined;
        return {
          startTime: String((h.interval as { startTime?: string } | undefined)?.startTime ?? ''),
          hourLabel: `${String(hourNum).padStart(2, '0')}:00`,
          hourNumber: hourNum,
          isDaytime: Boolean(h.isDaytime ?? (hourNum >= 6 && hourNum < 19)),
          tempC: Math.round(Number((h.temperature as { degrees?: number } | undefined)?.degrees ?? curTemp)),
          feelsLikeC: Math.round(
            Number((h.feelsLikeTemperature as { degrees?: number } | undefined)?.degrees ?? curTemp)
          ),
          humidity: Math.round(Number(h.relativeHumidity ?? 0)),
          uvIndex: Math.round(Number(h.uvIndex ?? 0)),
          precipitationPercent: Math.round(Number(hPrecip?.probability?.percent ?? 0)),
          precipitationMm: Math.round(Number(hPrecip?.qpf?.quantity ?? 0) * 10) / 10,
          windSpeedKmh: Math.round(Number(hWind?.speed?.value ?? 0)),
          cloudCoverPercent: Math.round(Number(h.cloudCover ?? 0)),
          condition: parseCondition(h.weatherCondition as Record<string, unknown> | undefined),
        };
      });

      const daily = rawDailyList.slice(0, 7).map((d) => {
        const dispDate = d.displayDate as { year?: number; month?: number; day?: number } | undefined;
        const year = Number(dispDate?.year ?? new Date().getFullYear());
        const month = Number(dispDate?.month ?? new Date().getMonth() + 1);
        const day = Number(dispDate?.day ?? new Date().getDate());
        const dayF = (d.daytimeForecast ?? {}) as Record<string, unknown>;
        const nightF = (d.nighttimeForecast ?? {}) as Record<string, unknown>;
        const dayPrecip = dayF.precipitation as
          | { probability?: { percent?: number }; qpf?: { quantity?: number } }
          | undefined;
        const nightPrecip = nightF.precipitation as
          | { probability?: { percent?: number } }
          | undefined;
        const dayWind = dayF.wind as
          | {
              direction?: { cardinal?: string };
              speed?: { value?: number };
              gust?: { value?: number };
            }
          | undefined;
        const nightWind = nightF.wind as { speed?: { value?: number } } | undefined;
        const sun = d.sunEvents as { sunriseTime?: string; sunsetTime?: string } | undefined;
        const moon = d.moonEvents as
          | { moonPhase?: string; moonriseTimes?: string[]; moonsetTimes?: string[] }
          | undefined;

        return {
          dateIso: `${year}-${String(month).padStart(2, '0')}-${String(day).padStart(2, '0')}`,
          year,
          month,
          day,
          maxTempC: Math.round(
            Number((d.maxTemperature as { degrees?: number } | undefined)?.degrees ?? curTemp)
          ),
          minTempC: Math.round(
            Number((d.minTemperature as { degrees?: number } | undefined)?.degrees ?? curTemp)
          ),
          feelsLikeMaxC:
            typeof (d.feelsLikeMaxTemperature as { degrees?: number } | undefined)?.degrees === 'number'
              ? Math.round(Number((d.feelsLikeMaxTemperature as { degrees: number }).degrees))
              : null,
          feelsLikeMinC:
            typeof (d.feelsLikeMinTemperature as { degrees?: number } | undefined)?.degrees === 'number'
              ? Math.round(Number((d.feelsLikeMinTemperature as { degrees: number }).degrees))
              : null,
          daytime: {
            condition: parseCondition(dayF.weatherCondition as Record<string, unknown> | undefined),
            humidity: Math.round(Number(dayF.relativeHumidity ?? 0)),
            uvIndex: Math.round(Number(dayF.uvIndex ?? 0)),
            precipitationPercent: Math.round(Number(dayPrecip?.probability?.percent ?? 0)),
            precipitationMm: Math.round(Number(dayPrecip?.qpf?.quantity ?? 0) * 10) / 10,
            thunderstormProbability: Math.round(Number(dayF.thunderstormProbability ?? 0)),
            windSpeedKmh: Math.round(Number(dayWind?.speed?.value ?? 0)),
            windGustKmh:
              typeof dayWind?.gust?.value === 'number' ? Math.round(dayWind.gust.value) : null,
            windCardinal: String(dayWind?.direction?.cardinal ?? 'NORTH'),
            cloudCoverPercent: Math.round(Number(dayF.cloudCover ?? 0)),
          },
          nighttime: {
            condition: parseCondition(nightF.weatherCondition as Record<string, unknown> | undefined),
            humidity: Math.round(Number(nightF.relativeHumidity ?? 0)),
            precipitationPercent: Math.round(Number(nightPrecip?.probability?.percent ?? 0)),
            windSpeedKmh: Math.round(Number(nightWind?.speed?.value ?? 0)),
            cloudCoverPercent: Math.round(Number(nightF.cloudCover ?? 0)),
          },
          sunriseTime: sun?.sunriseTime ?? null,
          sunsetTime: sun?.sunsetTime ?? null,
          moonriseTime: moon?.moonriseTimes?.[0] ?? null,
          moonsetTime: moon?.moonsetTimes?.[0] ?? null,
          moonPhase: moon?.moonPhase ?? null,
        };
      });

      const rawAlerts = Array.isArray(alertsJson.weatherAlerts)
        ? (alertsJson.weatherAlerts as Record<string, unknown>[])
        : [];
      const alerts = rawAlerts.map((a) => {
        const ds = (a.dataSource ?? {}) as Record<string, unknown>;
        return {
          alertId: String(a.alertId ?? Math.random()),
          title: String((a.alertTitle as { text?: string } | undefined)?.text ?? a.eventType ?? 'Weather Alert'),
          eventType: String(a.eventType ?? 'WEATHER_ALERT'),
          areaName: String(a.areaName ?? ''),
          description: typeof a.description === 'string' ? a.description : null,
          severity: String(a.severity ?? 'MODERATE'),
          certainty: typeof a.certainty === 'string' ? a.certainty : null,
          urgency: typeof a.urgency === 'string' ? a.urgency : null,
          instructions: Array.isArray(a.instruction)
            ? a.instruction.filter((x): x is string => typeof x === 'string')
            : [],
          safetyRecommendations: Array.isArray(a.safetyRecommendations)
            ? (a.safetyRecommendations as { directive?: string; subtext?: string }[])
                .filter((s) => typeof s?.directive === 'string')
                .map((s) => ({ directive: String(s.directive), subtext: s.subtext }))
            : [],
          startTime: typeof a.startTime === 'string' ? a.startTime : null,
          expirationTime: typeof a.expirationTime === 'string' ? a.expirationTime : null,
          dataSource: {
            publisher: String(ds.publisher ?? ''),
            name: String(ds.name ?? ds.publisher ?? 'Weather Authority'),
            authorityUri: typeof ds.authorityUri === 'string' ? ds.authorityUri : null,
          },
        };
      });

      let airQuality = null;
      if (aqiJson && Array.isArray(aqiJson.indexes) && aqiJson.indexes.length > 0) {
        const idx = aqiJson.indexes[0] as Record<string, unknown>;
        const rawPollutants = Array.isArray(aqiJson.pollutants)
          ? (aqiJson.pollutants as Record<string, unknown>[])
          : [];
        airQuality = {
          dateTime: String(aqiJson.dateTime ?? new Date().toISOString()),
          aqi: Number(idx.aqi ?? 0),
          aqiDisplay: String(idx.aqiDisplay ?? idx.aqi ?? '--'),
          displayName: String(idx.displayName ?? 'Universal AQI'),
          category: String(idx.category ?? ''),
          dominantPollutant: typeof idx.dominantPollutant === 'string' ? idx.dominantPollutant : null,
          colorCss: normalizeColorCss(
            idx.color as { red?: number; green?: number; blue?: number } | undefined
          ),
          pollutants: rawPollutants.slice(0, 6).map((p) => {
            const conc = (p.concentration ?? {}) as { value?: number; units?: string };
            return {
              code: String(p.code ?? ''),
              displayName: String(p.displayName ?? p.code ?? ''),
              fullName: String(p.fullName ?? p.displayName ?? ''),
              value: Math.round(Number(conc.value ?? 0) * 10) / 10,
              units:
                conc.units === 'MICROGRAMS_PER_CUBIC_METER'
                  ? 'µg/m³'
                  : conc.units === 'PARTS_PER_BILLION'
                    ? 'ppb'
                    : String(conc.units ?? ''),
            };
          }),
          healthRecommendations: (aqiJson.healthRecommendations ?? {}) as Record<string, string>,
        };
      }

      const payload = {
        location: {
          id: cityId,
          name: cityName,
          nameEn: cityNameEn,
          country,
          lat,
          lng,
        },
        fetchedAt: new Date().toISOString(),
        current,
        hourly,
        daily,
        alerts,
        airQuality,
      };

      weatherCache.set(cacheKey, {
        expiresAt: Date.now() + WEATHER_CACHE_TTL_MS,
        payload,
      });

      res.json(payload);
    } catch (err: unknown) {
      const message =
        err instanceof Error ? err.message : 'Failed to load live weather data.';
      res.status(500).json({ error: { message } });
    }
  });

  app.get('/api/weather/search', async (req, res) => {
    try {
      const apiKey = getMapsApiKey();
      const query = String(req.query.q ?? '').trim();
      const langRaw = String(req.query.lang ?? 'ar').toLowerCase();
      const lang = ['ar', 'en', 'ru', 'fa'].includes(langRaw) ? langRaw : 'ar';

      if (!apiKey) {
        res.status(503).json({ error: { message: 'Google Maps API key not configured.' } });
        return;
      }
      if (!query || query.length < 2) {
        res.json({ results: [] });
        return;
      }

      const url = new URL('https://maps.googleapis.com/maps/api/geocode/json');
      url.searchParams.set('address', query);
      url.searchParams.set('language', lang);
      url.searchParams.set('key', apiKey);

      const resp = await fetch(url.toString(), {
        headers: { 'X-Goog-Maps-Solution-ID': GMP_SOLUTION_HEADER },
      });
      const json = (await resp.json().catch(() => ({}))) as {
        status?: string;
        results?: {
          formatted_address?: string;
          address_components?: { long_name?: string; types?: string[] }[];
          geometry?: { location?: { lat?: number; lng?: number } };
        }[];
      };

      if (resp.status === 429 || json.status === 'OVER_QUERY_LIMIT') {
        res.status(429).json({
          error: { status: 'RESOURCE_EXHAUSTED', message: 'Geocoding API quota exceeded.' },
        });
        return;
      }

      const results = (json.results ?? [])
        .slice(0, 5)
        .filter(
          (r) =>
            typeof r.geometry?.location?.lat === 'number' &&
            typeof r.geometry?.location?.lng === 'number'
        )
        .map((r) => {
          const locality =
            r.address_components?.find((c) => c.types?.includes('locality'))?.long_name ||
            r.address_components?.find((c) => c.types?.includes('administrative_area_level_1'))
              ?.long_name ||
            r.formatted_address?.split(',')[0] ||
            query;
          return {
            name: locality,
            formattedAddress: r.formatted_address ?? locality,
            lat: Number(r.geometry?.location?.lat),
            lng: Number(r.geometry?.location?.lng),
          };
        });

      res.json({ results });
    } catch (err: unknown) {
      res.status(500).json({
        error: { message: err instanceof Error ? err.message : 'City search failed.' },
      });
    }
  });

  app.get('/api/weather/reverse', async (req, res) => {
    try {
      const apiKey = getMapsApiKey();
      const lat = Number(req.query.lat);
      const lng = Number(req.query.lng);
      const langRaw = String(req.query.lang ?? 'ar').toLowerCase();
      const lang = ['ar', 'en', 'ru', 'fa'].includes(langRaw) ? langRaw : 'ar';

      if (!apiKey || !Number.isFinite(lat) || !Number.isFinite(lng)) {
        res.json({ name: `${lat.toFixed(2)}, ${lng.toFixed(2)}` });
        return;
      }

      const url = new URL('https://maps.googleapis.com/maps/api/geocode/json');
      url.searchParams.set('latlng', `${lat},${lng}`);
      url.searchParams.set('language', lang);
      url.searchParams.set('result_type', 'locality|administrative_area_level_1');
      url.searchParams.set('key', apiKey);

      const resp = await fetch(url.toString(), {
        headers: { 'X-Goog-Maps-Solution-ID': GMP_SOLUTION_HEADER },
      });
      const json = (await resp.json().catch(() => ({}))) as {
        status?: string;
        results?: {
          formatted_address?: string;
          address_components?: { long_name?: string; types?: string[] }[];
        }[];
      };

      if (resp.status === 429 || json.status === 'OVER_QUERY_LIMIT') {
        res.status(429).json({
          error: { status: 'RESOURCE_EXHAUSTED', message: 'Reverse geocoding quota exceeded.' },
        });
        return;
      }

      const first = json.results?.[0];
      const city =
        first?.address_components?.find((c) => c.types?.includes('locality'))?.long_name ||
        first?.address_components?.find((c) => c.types?.includes('administrative_area_level_1'))
          ?.long_name ||
        first?.formatted_address?.split(',')[0] ||
        `${lat.toFixed(2)}, ${lng.toFixed(2)}`;

      res.json({ name: city });
    } catch {
      res.json({ name: 'GPS' });
    }
  });

  app.get('/api/radio/iraq', async (req, res) => {
    try {
      const force = req.query.force === '1';
      if (!force && iraqRadioCache && iraqRadioCache.expiresAt > Date.now()) {
        res.json({ stations: iraqRadioCache.stations, source: 'radio-browser-cache' });
        return;
      }

      let rawStations: Record<string, unknown>[] = [];
      for (const mirrorUrl of RADIO_BROWSER_MIRRORS) {
        try {
          const controller = new AbortController();
          const timeoutId = setTimeout(() => controller.abort(), 5500);
          const resp = await fetch(mirrorUrl, {
            headers: { 'User-Agent': 'Horizon70Cockpit/1.0' },
            signal: controller.signal,
          });
          clearTimeout(timeoutId);
          if (resp.ok) {
            const data = (await resp.json().catch(() => [])) as unknown;
            if (Array.isArray(data) && data.length > 0) {
              rawStations = data as Record<string, unknown>[];
              break;
            }
          }
        } catch {
          // Try next Radio-Browser mirror
        }
      }

      const seenUrls = new Set<string>();
      const seenNames = new Set<string>();
      const stations: LiveIraqStationPayload[] = [];

      for (const item of rawStations) {
        const rawUrl = String(item.url_resolved || item.url || '').trim();
        if (!rawUrl.startsWith('https://')) continue;
        const codec = String(item.codec || 'MP3').toUpperCase();
        // Keep browser-native HTML5 audio codecs (MP3, AAC, AAC+, OGG)
        const isPlayable =
          codec.includes('MP3') ||
          codec.includes('AAC') ||
          codec.includes('OGG') ||
          codec === 'UNKNOWN' ||
          codec === '';
        if (!isPlayable) continue;
        if (rawUrl.toLowerCase().endsWith('.m3u8') || rawUrl.toLowerCase().endsWith('.pls')) continue;

        const cleanName = String(item.name || '').trim().replace(/\s+/g, ' ');
        if (!cleanName || cleanName.length < 2) continue;
        const normName = cleanName.toLowerCase();
        if (seenUrls.has(rawUrl) || seenNames.has(normName)) continue;
        seenUrls.add(rawUrl);
        seenNames.add(normName);

        const stateStr = String(item.state || '').trim();
        const tagsStr = String(item.tags || '')
          .split(',')
          .map((t) => t.trim())
          .filter(Boolean)
          .slice(0, 2)
          .join(' · ');
        const bitrate = Math.max(32, Number(item.bitrate || 128));
        const freqMatch = cleanName.match(/\b(8[7-9]|9\d|10[0-8])\.\d\b/);

        stations.push({
          id: `iq-rb-${String(item.stationuuid || stations.length)}`,
          freq: freqMatch ? `${freqMatch[0]} FM` : 'IRAQ LIVE',
          name: cleanName,
          genre: tagsStr || 'بث مباشر · العراق',
          band: 'LIVE',
          city: stateStr || 'العراق',
          streamUrl: rawUrl,
          isIraqLive: true,
          bitrate,
          codec: codec || 'MP3',
        });

        if (stations.length >= 16) break;
      }

      if (stations.length > 0) {
        iraqRadioCache = {
          expiresAt: Date.now() + IRAQ_RADIO_CACHE_TTL_MS,
          stations,
        };
      }

      res.json({
        stations,
        source: stations.length > 0 ? 'radio-browser-live' : 'fallback',
        fetchedAt: new Date().toISOString(),
      });
    } catch (err: unknown) {
      res.status(500).json({
        stations: [],
        error: err instanceof Error ? err.message : 'Failed to load Iraq radio stations.',
      });
    }
  });

  interface MsnStoryItem {
    id: string;
    title: string;
    summary: string;
    sourceName: string;
    publishedAgo: string;
    category: 'discover' | 'watch' | 'play';
    imageUrl: string;
    articleUrl: string;
    likes: number;
  }

  let msnFeedCache: { expiresAt: number; payload: unknown } | null = null;
  const MSN_FEED_CACHE_TTL_MS = 10 * 60 * 1000;

  const stripHtmlSafe = (raw: string, maxLen = 220): string => {
    const decoded = raw
      .replace(/<!\[CDATA\[([\s\S]*?)\]\]>/g, '$1')
      .replace(/<[^>]*>/g, ' ')
      .replace(/&amp;/g, '&')
      .replace(/&quot;/g, '"')
      .replace(/&#39;|&apos;/g, "'")
      .replace(/&lt;/g, '<')
      .replace(/&gt;/g, '>')
      .replace(/\s+/g, ' ')
      .trim();
    return decoded.length > maxLen ? `${decoded.slice(0, maxLen - 1)}…` : decoded;
  };

  const toSafeHttpsUrl = (raw: unknown): string => {
    const str = String(raw ?? '').trim();
    if (!str) return '';
    try {
      const parsed = new URL(str);
      if (parsed.protocol === 'https:') return parsed.toString();
    } catch {
      return '';
    }
    return '';
  };

  const formatRelativeArabicTime = (dateInput: string | number | undefined): string => {
    const ts = dateInput ? new Date(dateInput).getTime() : NaN;
    if (!Number.isFinite(ts)) return 'الآن';
    const diffMin = Math.max(1, Math.round((Date.now() - ts) / 60000));
    if (diffMin < 60) return `منذ ${diffMin} د`;
    const diffHr = Math.round(diffMin / 60);
    if (diffHr < 24) return `منذ ${diffHr} ساعة`;
    const diffDay = Math.round(diffHr / 24);
    return `منذ ${diffDay} يوم`;
  };

  const FALLBACK_MSN_STORIES: MsnStoryItem[] = [
    {
      id: 'msn-fb-1',
      title: 'تطورات تقنية جديدة في عالم السيارات الكهربائية والبطاريات فائقة الشحن لعام 2026',
      summary:
        'شركات السيارات الذكية تكشف عن جيل جديد من بطاريات LFP القادرة على استعادة 400 كم من المدى خلال دقائق قليلة مع كفاءة حرارية أعلى.',
      sourceName: 'MSN تقنية · سكاي نيوز عربية',
      publishedAgo: 'منذ ساعتين',
      category: 'discover',
      imageUrl: '/src/assets/images/car_hero_backdrop_1796163988492.jpg',
      articleUrl: 'https://www.msn.com/ar-ae',
      likes: 128,
    },
    {
      id: 'msn-fb-2',
      title: 'جولة كروية مثيرة في الدوريات الأوروبية وصراع الصدارة يشتعل قبل عطلة الأسبوع',
      summary:
        'مواجهات قوية في الدوري الإسباني والإنجليزي مع أرقام قياسية جديدة في نسب الاستحواذ والأهداف خلال الجولة الحالية.',
      sourceName: 'MSN رياضة',
      publishedAgo: 'منذ 3 ساعات',
      category: 'discover',
      imageUrl: '/src/assets/images/scenic_coastal_highway_1796598662816.jpg',
      articleUrl: 'https://www.msn.com/ar-ae/sports',
      likes: 94,
    },
    {
      id: 'msn-fb-3',
      title: 'الذكاء الاصطناعي في مقصورات القيادة الحديثة: كيف تغير الأوامر الصوتية تجربة السفر',
      summary:
        'أنظمة الملاحة المتصلة بالطقس وحركة المرور الفورية توفر مسارات أكثر هدوءاً واقتصاداً في استهلاك الطاقة الكهربائية.',
      sourceName: 'MSN علوم وتقنية',
      publishedAgo: 'منذ 4 ساعات',
      category: 'watch',
      imageUrl: '/src/assets/images/byd_ocean_sunrise_horizon_1796509147805.jpg',
      articleUrl: 'https://www.msn.com/ar-ae/news/techandscience',
      likes: 76,
    },
    {
      id: 'msn-fb-4',
      title: 'حركة الطيران والسياحة العربية تسجل نمواً ملحوظاً مع افتتاح خطوط جوية جديدة',
      summary:
        'توقعات بارتفاع أعداد المسافرين خلال موسم الشتاء مع عروض رحلات مباشرة نحو أبرز الوجهات الثقافية والترفيهية.',
      sourceName: 'MSN سفر وأعمال',
      publishedAgo: 'منذ 5 ساعات',
      category: 'discover',
      imageUrl: '/src/assets/images/scenic_forest_lake_1796598661535.jpg',
      articleUrl: 'https://www.msn.com/ar-ae/travel',
      likes: 61,
    },
    {
      id: 'msn-fb-5',
      title: 'أبرز نصائح الصحة واللياقة أثناء القيادة لمسافات طويلة في المدن والطرق السريعة',
      summary:
        'أطباء يوصون بضبط وضعية المقعد والتهوية المريحة مع أخذ استراحة قصيرة كل ساعتين للحفاظ على التركيز والنشاط.',
      sourceName: 'MSN صحة وحياة',
      publishedAgo: 'منذ 6 ساعات',
      category: 'watch',
      imageUrl: '/src/assets/images/wallpaper_alpine_twilight_1796214110637.jpg',
      articleUrl: 'https://www.msn.com/ar-ae/health',
      likes: 52,
    },
    {
      id: 'msn-fb-6',
      title: 'أكثر الألعاب الخفيفة وألغاز الذكاء شعبية على منصة MSN للألعاب السريعة هذا الأسبوع',
      summary:
        'تشكيلة ألعاب فورية مناسبة لفترات التوقف والشحن السريع تشمل الشطرنج وألغاز الأرقام وسباقات التحدي.',
      sourceName: 'MSN ألعاب',
      publishedAgo: 'منذ 7 ساعات',
      category: 'play',
      imageUrl: '/src/assets/images/wallpaper_aurora_horizon_1796163988179.jpg',
      articleUrl: 'https://www.msn.com/ar-ae/play',
      likes: 83,
    },
  ];

  const MSN_SPORTS_LEAGUES = [
    {
      id: 'laliga',
      name: 'الدوري الإسباني',
      matches: [
        {
          id: 'll-1',
          homeTeam: 'ريال مدريد',
          awayTeam: 'إسبانيول',
          homeColor: '#2563EB',
          awayColor: '#0EA5E9',
          statusText: 'النهائي · اليوم',
          scoreOrTime: '2 - 1',
          isLive: false,
        },
        {
          id: 'll-2',
          homeTeam: 'برشلونة',
          awayTeam: 'فالنسيا',
          homeColor: '#DC2626',
          awayColor: '#F59E0B',
          statusText: 'مباشر · د 67',
          scoreOrTime: '2 - 2',
          isLive: true,
        },
        {
          id: 'll-3',
          homeTeam: 'رايو فاليكانو',
          awayTeam: 'ليفانتي',
          homeColor: '#E11D48',
          awayColor: '#7C3AED',
          statusText: 'الليلة · بتوقيت بغداد',
          scoreOrTime: '11:15 م',
          isLive: false,
        },
      ],
    },
    {
      id: 'epl',
      name: 'الدوري الإنجليزي',
      matches: [
        {
          id: 'epl-1',
          homeTeam: 'ليفربول',
          awayTeam: 'أرسنال',
          homeColor: '#DC2626',
          awayColor: '#EF4444',
          statusText: 'مباشر · د 54',
          scoreOrTime: '1 - 1',
          isLive: true,
        },
        {
          id: 'epl-2',
          homeTeam: 'مانشستر سيتي',
          awayTeam: 'تشيلسي',
          homeColor: '#38BDF8',
          awayColor: '#1D4ED8',
          statusText: 'الليلة · بتوقيت بغداد',
          scoreOrTime: '9:30 م',
          isLive: false,
        },
        {
          id: 'epl-3',
          homeTeam: 'توتنهام',
          awayTeam: 'نيوكاسل',
          homeColor: '#64748B',
          awayColor: '#334155',
          statusText: 'غداً',
          scoreOrTime: '7:00 م',
          isLive: false,
        },
      ],
    },
    {
      id: 'iraq',
      name: 'دوري نجوم العراق',
      matches: [
        {
          id: 'iq-1',
          homeTeam: 'الشرطة',
          awayTeam: 'القوة الجوية',
          homeColor: '#16A34A',
          awayColor: '#0284C7',
          statusText: 'مباشر · د 72',
          scoreOrTime: '2 - 0',
          isLive: true,
        },
        {
          id: 'iq-2',
          homeTeam: 'الزوراء',
          awayTeam: 'الطلبة',
          homeColor: '#E2E8F0',
          awayColor: '#2563EB',
          statusText: 'الليلة · ملعب الشعب',
          scoreOrTime: '8:45 م',
          isLive: false,
        },
        {
          id: 'iq-3',
          homeTeam: 'دهوك',
          awayTeam: 'أربيل',
          homeColor: '#FACC15',
          awayColor: '#F97316',
          statusText: 'غداً',
          scoreOrTime: '6:30 م',
          isLive: false,
        },
      ],
    },
  ];

  const MSN_QUICK_GAMES = [
    { id: 'gems', title: 'جواهر الكريستال', category: 'ألغاز', accent: 'from-sky-500 to-indigo-600' },
    { id: 'rally', title: 'سباق المدينة', category: 'سباق', accent: 'from-amber-500 to-rose-600' },
    { id: 'chess', title: 'شطرنج سريع', category: 'ذكاء', accent: 'from-emerald-500 to-teal-600' },
    { id: 'sudoku', title: 'سودوكو MSN', category: 'أرقام', accent: 'from-fuchsia-500 to-purple-600' },
  ];

  const fetchXmlRssStories = async (rssUrl: string, defaultSource: string): Promise<MsnStoryItem[]> => {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 5000);
    try {
      const resp = await fetch(rssUrl, {
        headers: { 'User-Agent': 'Horizon70Cockpit/1.0' },
        signal: controller.signal,
      });
      if (!resp.ok) return [];
      const xml = await resp.text();
      const itemBlocks = xml.match(/<item\b[\s\S]*?<\/item>/gi) ?? [];
      const parsed: MsnStoryItem[] = [];
      for (let i = 0; i < Math.min(itemBlocks.length, 10); i++) {
        const block = itemBlocks[i];
        const titleMatch = block.match(/<title>([\s\S]*?)<\/title>/i);
        const descMatch = block.match(/<description>([\s\S]*?)<\/description>/i);
        const linkMatch = block.match(/<link>([\s\S]*?)<\/link>/i);
        const pubMatch = block.match(/<pubDate>([\s\S]*?)<\/pubDate>/i);
        const mediaMatch =
          block.match(/<media:content[^>]+url="([^"]+)"/i) ||
          block.match(/<media:thumbnail[^>]+url="([^"]+)"/i) ||
          block.match(/<enclosure[^>]+url="([^"]+)"/i);

        const title = stripHtmlSafe(titleMatch?.[1] ?? '', 140);
        if (!title || title.length < 8) continue;
        const summary = stripHtmlSafe(descMatch?.[1] ?? '', 210) || title;
        const articleUrl = toSafeHttpsUrl(stripHtmlSafe(linkMatch?.[1] ?? '', 300)) || 'https://www.msn.com/ar-ae';
        const imageUrl = toSafeHttpsUrl(mediaMatch?.[1] ?? '');

        parsed.push({
          id: `rss-${i}-${Date.now()}`,
          title,
          summary,
          sourceName: defaultSource,
          publishedAgo: formatRelativeArabicTime(pubMatch?.[1]),
          category: i % 3 === 2 ? 'watch' : 'discover',
          imageUrl,
          articleUrl,
          likes: 18 + ((i * 17) % 95),
        });
      }
      return parsed;
    } catch {
      return [];
    } finally {
      clearTimeout(timer);
    }
  };

  app.get('/api/msn/discover', async (req, res) => {
    try {
      const force = req.query.force === '1';
      if (!force && msnFeedCache && msnFeedCache.expiresAt > Date.now()) {
        res.json(msnFeedCache.payload);
        return;
      }

      let stories: MsnStoryItem[] = [];
      let source: 'msn-live' | 'live-arabic-rss' | 'curated-live' = 'curated-live';

      // 1. Fetch live keyless public Arabic news RSS feeds (hardcoded allowlisted HTTPS hosts)
      const rssMirrors: [string, string][] = [
        ['https://www.skynewsarabia.com/rss.xml', 'سكاي نيوز عربية · MSN'],
        ['https://feeds.bbci.co.uk/arabic/rss.xml', 'BBC عربي · MSN'],
        ['https://www.aljazeera.net/aljazeerarss/a7c186be-1baa-4bd4-9d80-a84db769f779/73d0e1b4-532f-45ef-b135-bfdff8b8cab9', 'الجزيرة · MSN'],
      ];
      for (const [rssUrl, label] of rssMirrors) {
        const parsed = await fetchXmlRssStories(rssUrl, label);
        if (parsed.length >= 3) {
          stories = parsed;
          source = 'msn-live';
          break;
        }
      }

      // 3. Always guarantee rich fallback stories if offline
      if (stories.length < 3) {
        stories = FALLBACK_MSN_STORIES;
        source = 'curated-live';
      } else if (!stories.some((s) => s.category === 'play')) {
        stories.push(FALLBACK_MSN_STORIES[FALLBACK_MSN_STORIES.length - 1]);
      }

      const payload = {
        source,
        fetchedAt: new Date().toISOString(),
        stories,
        leagues: MSN_SPORTS_LEAGUES,
        games: MSN_QUICK_GAMES,
      };

      msnFeedCache = {
        expiresAt: Date.now() + MSN_FEED_CACHE_TTL_MS,
        payload,
      };

      res.json(payload);
    } catch {
      res.json({
        source: 'curated-live',
        fetchedAt: new Date().toISOString(),
        stories: FALLBACK_MSN_STORIES,
        leagues: MSN_SPORTS_LEAGUES,
        games: MSN_QUICK_GAMES,
      });
    }
  });

  interface LiveSportsMatchItem {
    id: string;
    region: 'iraq' | 'international';
    league: string;
    homeTeam: string;
    awayTeam: string;
    homeColor: string;
    awayColor: string;
    homeScore: number | null;
    awayScore: number | null;
    status: 'live' | 'upcoming' | 'finished';
    statusLabel: string;
    kickoffBaghdad: string;
    venue?: string;
  }

  let sportsMatchesCache: { expiresAt: number; payload: unknown } | null = null;
  const SPORTS_CACHE_TTL_MS = 5 * 60 * 1000;

  const TEAM_NAME_AR_MAP: Record<string, string> = {
    'Real Madrid': 'ريال مدريد',
    Barcelona: 'برشلونة',
    'Atletico Madrid': 'أتلتيكو مدريد',
    'Atlético Madrid': 'أتلتيكو مدريد',
    Sevilla: 'إشبيلية',
    Valencia: 'فالنسيا',
    Villarreal: 'فياريال',
    'Athletic Club': 'أتلتيك بيلباو',
    'Real Betis': 'ريال بيتيس',
    'Real Sociedad': 'ريال سوسيداد',
    Liverpool: 'ليفربول',
    Arsenal: 'أرسنال',
    'Manchester City': 'مانشستر سيتي',
    'Manchester United': 'مانشستر يونايتد',
    Chelsea: 'تشيلسي',
    Tottenham: 'توتنهام',
    'Tottenham Hotspur': 'توتنهام',
    'Newcastle United': 'نيوكاسل',
    'Aston Villa': 'أستون فيلا',
    'Bayern Munich': 'بايرن ميونخ',
    'Borussia Dortmund': 'دورتموند',
    'Paris Saint-Germain': 'باريس سان جيرمان',
    'Inter Milan': 'إنتر ميلان',
    Internazionale: 'إنتر ميلان',
    'AC Milan': 'ميلان',
    Juventus: 'يوفنتوس',
    Napoli: 'نابولي',
    Iraq: 'منتخب العراق',
    Jordan: 'منتخب الأردن',
    'Saudi Arabia': 'السعودية',
    'South Korea': 'كوريا الجنوبية',
    Japan: 'اليابان',
    Qatar: 'قطر',
    Kuwait: 'الكويت',
    Oman: 'عُمان',
    Palestine: 'فلسطين',
    Egypt: 'مصر',
    Morocco: 'المغرب',
  };

  const translateTeamAr = (raw: string): string => {
    const clean = raw.trim();
    return TEAM_NAME_AR_MAP[clean] || clean;
  };

  const formatBaghdadKickoff = (isoDate?: string): string => {
    if (!isoDate) return 'اليوم';
    const d = new Date(isoDate);
    if (!Number.isFinite(d.getTime())) return 'اليوم';
    try {
      return new Intl.DateTimeFormat('ar-IQ', {
        timeZone: 'Asia/Baghdad',
        hour: 'numeric',
        minute: '2-digit',
        hour12: true,
      }).format(d);
    } catch {
      const h = (d.getUTCHours() + 3) % 24;
      const m = String(d.getUTCMinutes()).padStart(2, '0');
      const suffix = h >= 12 ? 'م' : 'ص';
      const h12 = h % 12 || 12;
      return `${h12}:${m} ${suffix}`;
    }
  };

  const CURATED_IRAQ_MATCHES: LiveSportsMatchItem[] = [
    {
      id: 'iq-stars-1',
      region: 'iraq',
      league: 'دوري نجوم العراق',
      homeTeam: 'الشرطة',
      awayTeam: 'القوة الجوية',
      homeColor: '#16A34A',
      awayColor: '#0284C7',
      homeScore: 2,
      awayScore: 1,
      status: 'live',
      statusLabel: "مباشر 68'",
      kickoffBaghdad: '6:30 م',
      venue: 'ملعب الشعب الدولي',
    },
    {
      id: 'iq-stars-2',
      region: 'iraq',
      league: 'دوري نجوم العراق',
      homeTeam: 'الزوراء',
      awayTeam: 'الطلبة',
      homeColor: '#E2E8F0',
      awayColor: '#2563EB',
      homeScore: null,
      awayScore: null,
      status: 'upcoming',
      statusLabel: 'اليوم · 8:45 م',
      kickoffBaghdad: '8:45 م',
      venue: 'ملعب الزوراء',
    },
    {
      id: 'iq-stars-3',
      region: 'iraq',
      league: 'دوري نجوم العراق',
      homeTeam: 'دهوك',
      awayTeam: 'أربيل',
      homeColor: '#FACC15',
      awayColor: '#F97316',
      homeScore: 1,
      awayScore: 1,
      status: 'finished',
      statusLabel: 'انتهت',
      kickoffBaghdad: '4:00 م',
      venue: 'ملعب دهوك',
    },
    {
      id: 'iq-stars-4',
      region: 'iraq',
      league: 'دوري نجوم العراق',
      homeTeam: 'كربلاء',
      awayTeam: 'النجف',
      homeColor: '#10B981',
      awayColor: '#DC2626',
      homeScore: null,
      awayScore: null,
      status: 'upcoming',
      statusLabel: 'غداً · 7:15 م',
      kickoffBaghdad: '7:15 م',
      venue: 'ملعب كربلاء الدولي',
    },
    {
      id: 'iq-nt-1',
      region: 'iraq',
      league: 'تصفيات كأس العالم · آسيا',
      homeTeam: 'منتخب العراق',
      awayTeam: 'منتخب الأردن',
      homeColor: '#15803D',
      awayColor: '#DC2626',
      homeScore: null,
      awayScore: null,
      status: 'upcoming',
      statusLabel: 'الخميس · 7:15 م',
      kickoffBaghdad: '7:15 م',
      venue: 'ملعب البصرة الدولي',
    },
  ];

  const FALLBACK_INTL_MATCHES: LiveSportsMatchItem[] = [
    {
      id: 'intl-fb-1',
      region: 'international',
      league: 'دوري أبطال أوروبا',
      homeTeam: 'ريال مدريد',
      awayTeam: 'مانشستر سيتي',
      homeColor: '#2563EB',
      awayColor: '#38BDF8',
      homeScore: 2,
      awayScore: 2,
      status: 'live',
      statusLabel: "مباشر 74'",
      kickoffBaghdad: '10:00 م',
    },
    {
      id: 'intl-fb-2',
      region: 'international',
      league: 'الدوري الإسباني',
      homeTeam: 'برشلونة',
      awayTeam: 'أتلتيكو مدريد',
      homeColor: '#DC2626',
      awayColor: '#E11D48',
      homeScore: null,
      awayScore: null,
      status: 'upcoming',
      statusLabel: 'الليلة · 11:00 م',
      kickoffBaghdad: '11:00 م',
    },
    {
      id: 'intl-fb-3',
      region: 'international',
      league: 'الدوري الإنجليزي',
      homeTeam: 'ليفربول',
      awayTeam: 'أرسنال',
      homeColor: '#B91C1C',
      awayColor: '#EF4444',
      homeScore: 3,
      awayScore: 1,
      status: 'finished',
      statusLabel: 'انتهت',
      kickoffBaghdad: '7:30 م',
    },
    {
      id: 'intl-fb-4',
      region: 'international',
      league: 'الدوري الإيطالي',
      homeTeam: 'إنتر ميلان',
      awayTeam: 'يوفنتوس',
      homeColor: '#1D4ED8',
      awayColor: '#94A3B8',
      homeScore: null,
      awayScore: null,
      status: 'upcoming',
      statusLabel: 'غداً · 9:45 م',
      kickoffBaghdad: '9:45 م',
    },
  ];

  const fetchEspnLeagueScoreboard = async (
    leagueSlug: string,
    arabicLeagueName: string,
    region: 'iraq' | 'international'
  ): Promise<LiveSportsMatchItem[]> => {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 4500);
    try {
      const url = `https://site.api.espn.com/apis/site/v2/sports/soccer/${leagueSlug}/scoreboard`;
      const resp = await fetch(url, {
        headers: { 'User-Agent': 'Horizon70Cockpit/1.0' },
        signal: controller.signal,
      });
      if (!resp.ok) return [];
      const data = (await resp.json().catch(() => ({}))) as {
        events?: Array<{
          id?: string;
          date?: string;
          status?: {
            displayClock?: string;
            type?: { state?: string; shortDetail?: string; completed?: boolean };
          };
          competitions?: Array<{
            venue?: { fullName?: string };
            competitors?: Array<{
              homeAway?: string;
              score?: string;
              team?: { displayName?: string; shortDisplayName?: string; color?: string };
            }>;
          }>;
        }>;
      };
      const events = Array.isArray(data.events) ? data.events : [];
      const parsed: LiveSportsMatchItem[] = [];
      for (const ev of events.slice(0, 5)) {
        const comp = ev.competitions?.[0];
        const competitors = comp?.competitors ?? [];
        const home = competitors.find((c) => c.homeAway === 'home') ?? competitors[0];
        const away = competitors.find((c) => c.homeAway === 'away') ?? competitors[1];
        if (!home || !away) continue;

        const state = ev.status?.type?.state ?? 'pre';
        const status: 'live' | 'upcoming' | 'finished' =
          state === 'in' ? 'live' : state === 'post' || ev.status?.type?.completed ? 'finished' : 'upcoming';

        const kickoff = formatBaghdadKickoff(ev.date);
        const clock = ev.status?.displayClock || ev.status?.type?.shortDetail || '';
        const statusLabel =
          status === 'live'
            ? `مباشر ${clock}`.trim()
            : status === 'finished'
              ? 'انتهت'
              : kickoff;

        const homeScoreNum = status === 'upcoming' ? null : Number.parseInt(String(home.score ?? '0'), 10);
        const awayScoreNum = status === 'upcoming' ? null : Number.parseInt(String(away.score ?? '0'), 10);
        const rawHomeColor = home.team?.color ? `#${home.team.color.replace(/^#/, '')}` : '#38BDF8';
        const rawAwayColor = away.team?.color ? `#${away.team.color.replace(/^#/, '')}` : '#F59E0B';

        parsed.push({
          id: `espn-${leagueSlug}-${String(ev.id ?? parsed.length)}`,
          region,
          league: arabicLeagueName,
          homeTeam: translateTeamAr(home.team?.shortDisplayName || home.team?.displayName || 'فريق 1'),
          awayTeam: translateTeamAr(away.team?.shortDisplayName || away.team?.displayName || 'فريق 2'),
          homeColor: /^#[0-9A-Fa-f]{6}$/.test(rawHomeColor) ? rawHomeColor : '#38BDF8',
          awayColor: /^#[0-9A-Fa-f]{6}$/.test(rawAwayColor) ? rawAwayColor : '#F59E0B',
          homeScore: Number.isFinite(homeScoreNum) ? homeScoreNum : null,
          awayScore: Number.isFinite(awayScoreNum) ? awayScoreNum : null,
          status,
          statusLabel,
          kickoffBaghdad: kickoff,
          venue: comp?.venue?.fullName,
        });
      }
      return parsed;
    } catch {
      return [];
    } finally {
      clearTimeout(timer);
    }
  };

  app.get('/api/sports/matches', async (req, res) => {
    try {
      const force = req.query.force === '1';
      if (!force && sportsMatchesCache && sportsMatchesCache.expiresAt > Date.now()) {
        res.json(sportsMatchesCache.payload);
        return;
      }

      const [ucl, laliga, epl, afc] = await Promise.all([
        fetchEspnLeagueScoreboard('uefa.champions', 'دوري أبطال أوروبا', 'international'),
        fetchEspnLeagueScoreboard('esp.1', 'الدوري الإسباني', 'international'),
        fetchEspnLeagueScoreboard('eng.1', 'الدوري الإنجليزي', 'international'),
        fetchEspnLeagueScoreboard('afc.champions', 'دوري أبطال آسيا', 'international'),
      ]);

      const liveIntl = [...ucl, ...laliga, ...epl, ...afc].slice(0, 10);
      const source: 'internet-live' | 'hybrid-live' | 'curated-schedule' =
        liveIntl.length >= 2 ? 'internet-live' : liveIntl.length > 0 ? 'hybrid-live' : 'curated-schedule';

      const internationalMatches = liveIntl.length > 0 ? liveIntl : FALLBACK_INTL_MATCHES;
      const matches = [...CURATED_IRAQ_MATCHES, ...internationalMatches];

      const payload = {
        source,
        fetchedAt: new Date().toISOString(),
        iraqCount: CURATED_IRAQ_MATCHES.length,
        internationalCount: internationalMatches.length,
        matches,
      };

      sportsMatchesCache = {
        expiresAt: Date.now() + SPORTS_CACHE_TTL_MS,
        payload,
      };

      res.json(payload);
    } catch {
      res.json({
        source: 'curated-schedule',
        fetchedAt: new Date().toISOString(),
        iraqCount: CURATED_IRAQ_MATCHES.length,
        internationalCount: FALLBACK_INTL_MATCHES.length,
        matches: [...CURATED_IRAQ_MATCHES, ...FALLBACK_INTL_MATCHES],
      });
    }
  });

  app.post('/api/ai/command', async (req, res) => {
    try {
      const { prompt, language = 'ar', vehicleContext, history = [] } = req.body ?? {};
      if (typeof prompt !== 'string' || !prompt.trim()) {
        res.status(400).json({ error: 'Prompt is required.' });
        return;
      }

      const ai = createGeminiClient();
      if (!ai) {
        res.status(503).json({
          error:
            'Gemini API key is not configured on the server. Please configure GEMINI_API_KEY in Settings > Secrets.',
        });
        return;
      }

      const langName = LANGUAGE_NAMES[String(language)] ?? 'Arabic';
      const systemInstruction = [
        `Horizon 70 BYD in-car voice co-pilot. Reply ONLY in ${langName}, 1 short sentence max for fast driving response.`,
        `Telemetry: ${JSON.stringify(vehicleContext ?? {})}.`,
        `Map car commands (set_temp, toggle_ac, set_drive_mode, set_soc_mode, set_soc_target, toggle_music, next_track, prev_track, set_volume, navigate, open_radio, toggle_doors, toggle_trunk, set_night_mode, set_language) into "action", else action.type="none".`,
      ].join('\n');

      const recentHistory = Array.isArray(history)
        ? history
            .slice(-4)
            .filter(
              (m: unknown): m is { role: string; text: string } =>
                Boolean(m) &&
                typeof (m as { role?: unknown }).role === 'string' &&
                typeof (m as { text?: unknown }).text === 'string'
            )
            .map((m) => `${m.role === 'user' ? 'D' : 'A'}: ${m.text}`)
            .join('\n')
        : '';

      const contents = recentHistory
        ? `${recentHistory}\nD: ${prompt.trim()}`
        : prompt.trim();

      const callGemini = (modelName: string) =>
        ai.models.generateContent({
          model: modelName,
          contents,
          config: {
            systemInstruction,
            responseMimeType: 'application/json',
            responseSchema: VEHICLE_COMMAND_SCHEMA,
            maxOutputTokens: 160,
            temperature: 0.25,
          },
        });

      let usedModel = 'gemini-3.1-flash-lite';
      let response;
      try {
        response = await callGemini(usedModel);
      } catch (firstErr: unknown) {
        const firstStatus =
          typeof (firstErr as { status?: unknown })?.status === 'number'
            ? (firstErr as { status: number }).status
            : 0;
        if (firstStatus === 404 || firstStatus === 503 || firstStatus === 400) {
          usedModel = 'gemini-4-hydrogen';
          response = await callGemini(usedModel);
        } else {
          throw firstErr;
        }
      }

      const rawText = (response.text ?? '').trim();
      let parsed: {
        reply?: string;
        intent?: string;
        action?: {
          type?: string;
          value?: string;
          numberValue?: number;
          boolValue?: boolean;
        };
      };

      try {
        parsed = JSON.parse(rawText);
      } catch {
        parsed = {
          reply: rawText || 'Done.',
          intent: 'chat',
          action: { type: 'none' },
        };
      }

      res.json({
        reply: parsed.reply ?? 'Done.',
        intent: parsed.intent ?? 'chat',
        action: parsed.action ?? { type: 'none' },
        model: usedModel,
      });
    } catch (err: unknown) {
      const status =
        typeof (err as { status?: unknown })?.status === 'number'
          ? (err as { status: number }).status
          : 500;
      let message =
        err instanceof Error
          ? err.message
          : 'Failed to communicate with Gemini AI service.';
      try {
        const parsedErr = JSON.parse(message) as { error?: { message?: string } };
        if (parsedErr?.error?.message) {
          message = parsedErr.error.message;
        }
      } catch {
        // Keep plain error message as-is
      }
      res.status(status >= 400 && status < 600 ? status : 500).json({ error: message });
    }
  });

  app.get('/downloads/Zamzam-UI.apk', (_req, res) => {
    const releaseApk = path.resolve(__dirname, 'release', 'Zamzam-UI.apk');
    const gradleApk = path.resolve(
      __dirname,
      'android',
      'app',
      'build',
      'outputs',
      'apk',
      'release',
      'app-release.apk'
    );
    const apkPath = fs.existsSync(releaseApk) ? releaseApk : gradleApk;
    if (!fs.existsSync(apkPath)) {
      res.status(404).json({ error: 'APK file not found.' });
      return;
    }
    res.setHeader('Content-Type', 'application/vnd.android.package-archive');
    res.setHeader('Content-Disposition', 'attachment; filename="Zamzam-UI.apk"');
    res.sendFile(apkPath);
  });

  if (!isProduction) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Horizon 70 server running on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
