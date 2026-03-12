package com.xm.search.service;

import com.xm.search.model.SearchRequest;
import com.xm.search.model.SearchResponse;
import com.xm.search.model.SearchResult;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpEntity;
import org.springframework.http.HttpHeaders;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Service;
import org.springframework.web.client.RestTemplate;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

@Service
public class SearchService {

    private static final Logger log = LoggerFactory.getLogger(SearchService.class);

    private final RestTemplate restTemplate;
    private final EmbeddingService embeddingService;

    @Value("${qdrant.host}")
    private String qdrantHost;

    @Value("${qdrant.port}")
    private int qdrantPort;

    @Value("${qdrant.collection-name}")
    private String collectionName;

    public SearchService(@Qualifier("qdrantRestTemplate") RestTemplate qdrantRestTemplate,
                         EmbeddingService embeddingService) {
        this.restTemplate     = qdrantRestTemplate;
        this.embeddingService = embeddingService;
    }

    /**
     * Perform vector search:
     *  1. Embed the query string via Llama 3 70B HF endpoint
     *  2. POST to Qdrant REST /collections/{name}/points/search
     *  3. Return results sorted by cosine similarity (highest first)
     */
    public SearchResponse search(SearchRequest request) {
        long start = System.currentTimeMillis();

        // Step 1 – embed query
        float[] queryVector = embeddingService.embed(request.getQuery());
        log.info("Embedded query '{}' -> dim={}", request.getQuery(), queryVector.length);

        // Step 2 – build Qdrant REST search request body
        Map<String, Object> searchBody = buildSearchBody(request, queryVector);

        // Step 3 – call Qdrant REST API
        String url = "http://" + qdrantHost + ":" + qdrantPort
            + "/collections/" + collectionName + "/points/search";

        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.APPLICATION_JSON);
        HttpEntity<Map<String, Object>> entity = new HttpEntity<Map<String, Object>>(searchBody, headers);

        @SuppressWarnings("unchecked")
        Map<String, Object> qdrantResponse = restTemplate.postForObject(url, entity, Map.class);

        // Step 4 – map results
        List<SearchResult> results = mapResults(qdrantResponse);

        long latency = System.currentTimeMillis() - start;
        log.info("Search for '{}' returned {} results in {}ms",
            request.getQuery(), results.size(), latency);

        return new SearchResponse(request.getQuery(), results.size(), latency, results);
    }

    // -------------------------------------------------------------------------
    // helpers
    // -------------------------------------------------------------------------

    private Map<String, Object> buildSearchBody(SearchRequest request, float[] queryVector) {
        Map<String, Object> body = new HashMap<String, Object>();
        body.put("vector",          toFloatList(queryVector));
        body.put("limit",           request.getTopK());
        body.put("score_threshold", request.getMinScore().floatValue());
        body.put("with_payload",    true);

        Map<String, Object> params = new HashMap<String, Object>();
        params.put("hnsw_ef", 128);
        params.put("exact",   false);
        body.put("params", params);

        // Optional category filter on root_category payload field
        if (request.getCategoryFilter() != null
                && !request.getCategoryFilter().trim().isEmpty()) {

            Map<String, Object> matchValue = new HashMap<String, Object>();
            matchValue.put("value", request.getCategoryFilter());

            Map<String, Object> fieldCondition = new HashMap<String, Object>();
            fieldCondition.put("key",   "root_category");
            fieldCondition.put("match", matchValue);

            Map<String, Object> filter = new HashMap<String, Object>();
            filter.put("must", Arrays.asList(fieldCondition));

            body.put("filter", filter);
        }

        return body;
    }

    @SuppressWarnings("unchecked")
    private List<SearchResult> mapResults(Map<String, Object> qdrantResponse) {
        List<SearchResult> results = new ArrayList<SearchResult>();
        if (qdrantResponse == null) {
            return results;
        }

        List<Map<String, Object>> hits =
            (List<Map<String, Object>>) qdrantResponse.get("result");
        if (hits == null) {
            return results;
        }

        for (Map<String, Object> hit : hits) {
            Map<String, Object> payload =
                (Map<String, Object>) hit.get("payload");
            if (payload == null) {
                payload = new HashMap<String, Object>();
            }

            double score = toDouble(hit.get("score"));

            SearchResult result = new SearchResult(
                getString(payload, "asin"),
                getString(payload, "title"),
                getString(payload, "brand"),
                getString(payload, "description"),
                getString(payload, "features"),
                getString(payload, "categories"),
                getString(payload, "root_category"),
                toDouble(payload.get("rating")),
                toInt(payload.get("reviews_count")),
                getString(payload, "final_price"),
                getString(payload, "availability"),
                getString(payload, "image_url"),
                getString(payload, "department"),
                score
            );
            results.add(result);
        }
        return results;
    }

    private static List<Float> toFloatList(float[] arr) {
        List<Float> list = new ArrayList<Float>(arr.length);
        for (float v : arr) {
            list.add(v);
        }
        return list;
    }

    private static String getString(Map<String, Object> map, String key) {
        Object v = map.get(key);
        return v != null ? v.toString() : "";
    }

    private static double toDouble(Object v) {
        if (v instanceof Number) {
            return ((Number) v).doubleValue();
        }
        return 0.0;
    }

    private static int toInt(Object v) {
        if (v instanceof Number) {
            return ((Number) v).intValue();
        }
        return 0;
    }
}
