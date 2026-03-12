package com.xm.search.config;

import io.swagger.v3.oas.models.OpenAPI;
import io.swagger.v3.oas.models.info.Info;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

@Configuration
public class OpenApiConfig {

    @Bean
    public OpenAPI openAPI() {
        return new OpenAPI()
            .info(new Info()
                .title("Semantic Search API")
                .description(
                    "Vector-based product search powered by SentenceTransformer " +
                    "(all-MiniLM-L6-v2) embeddings and Qdrant vector database."
                )
                .version("1.0.0")
            );
    }
}
